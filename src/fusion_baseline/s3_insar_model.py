"""Step 3 (Option A): predict InSAR consensus velocity with spatial block CV, ablations, importance, robustness."""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import r2_score, roc_auc_score

HERE = Path(__file__).resolve().parents[2]
W, OUT = HERE / "work", HERE / "outputs"
X = pd.read_csv(W / "sections_features.csv")
T = pd.read_csv(W / "targets.csv")
A = pd.read_csv(W / "signatures_anomalies.csv")
D = X.merge(T.drop(columns="chainage_m"), on="section_id").merge(A.drop(columns="chainage_m"), on="section_id")
BLOCK = 500
D["block"] = (D.chainage_m // BLOCK).astype(int)
rep = []

def cols(prefix_list, exclude=()):
    return [c for c in X.columns if c.startswith(tuple(prefix_list)) and not c.endswith(("_source",)) and c not in exclude
            and not any(e in c for e in ("red_median", "green_median", "blue_median"))]

GROUPS = {
    "env": cols(["env_"]),
    "ahn4": cols(["ahn4_"]),
    "ahn6": cols(["ahn6_"]),
    "mls": cols(["mls_"]),
    "diffs": cols(["d_mls_ahn6", "d_ahn6_ahn4"]) + ["ahn_dz_core"],
    "anomaly": ["ahn4_anom", "ahn6_anom", "mls_anom", "anom_mean"] + [f"{s}_{k}" for s in ("ahn4", "ahn6", "mls") for k in ("iso", "mah", "rec", "rz")],
}
# remove datum-dependent absolute heights (MLS offset) and raw counts that only reflect density
DROP = ("_z_median", "_z_p10", "_z_p90", "_n_points")
for k in GROUPS:
    GROUPS[k] = [c for c in GROUPS[k] if not c.endswith(DROP)]
GROUPS["all"] = sum((GROUPS[k] for k in ("env", "ahn4", "ahn6", "mls", "diffs", "anomaly")), [])
GROUPS["pointcloud"] = sum((GROUPS[k] for k in ("ahn4", "ahn6", "mls", "diffs")), [])

def models():
    return {
        "ridge": make_pipeline(SimpleImputer(strategy="median"), RobustScaler(), RidgeCV(alphas=np.logspace(0, 4, 12))),
        "hgb": HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=250, min_samples_leaf=25,
                                             l2_regularization=1.0, random_state=0),
        "mlp": make_pipeline(SimpleImputer(strategy="median"), RobustScaler(),
                             MLPRegressor(hidden_layer_sizes=(32, 16), alpha=1.0, max_iter=600, early_stopping=True, random_state=0)),
    }

def clipy(y): return np.clip(y, *np.nanpercentile(y, [1, 99]))

def cv(feats, target="insar_vel", mname="hgb", data=D, weights=True, n_splits=5):
    d = data[data[target].notna() & (data.insar_npts >= 3)].reset_index(drop=True)
    Xf, y, g = d[feats], clipy(d[target].values), d.block.values
    pred = np.full(len(d), np.nan)
    for tr, te in GroupKFold(n_splits).split(Xf, y, g):
        m = models()[mname]
        if mname == "hgb":
            m.fit(Xf.iloc[tr], y[tr], sample_weight=np.sqrt(d.insar_npts.values[tr]) if weights else None)
        else:
            m.fit(Xf.iloc[tr], y[tr])
        pred[te] = m.predict(Xf.iloc[te])
    rho = stats.spearmanr(pred, y)[0]
    auc = roc_auc_score(y < np.nanpercentile(y, 15), -pred)
    return dict(n=len(d), r2=r2_score(y, pred), rho=rho, auc_low15=auc), pred, y, d

rep.append("Target: consensus InSAR LOS velocity (per-dataset median removed), sections with >=3 InSAR pts; "
           f"blocks of {BLOCK} m, GroupKFold(5). R2/rho out-of-block; AUC = detect lowest-15% velocities.")
# ---- baselines + model comparison ----
rows = []
base = D[D.insar_vel.notna() & (D.insar_npts >= 3)]
if (W / "insar_model_comparison.csv").exists():
    R = pd.read_csv(W / "insar_model_comparison.csv")
else:
    rows.append(dict(model="mean-baseline", feats="-", n=len(base), r2=0.0, rho=0.0, auc_low15=0.5))
    rows.append({**dict(model="hgb", feats="chainage-only"), **cv(["chainage_m"], mname="hgb")[0]})
    for fname in ("env", "ahn6", "mls", "pointcloud", "anomaly", "all"):
        for mn in ("ridge", "hgb", "mlp"):
            r, *_ = cv(GROUPS[fname], mname=mn)
            print(fname, mn, round(r["rho"], 3), flush=True)
            rows.append(dict(model=mn, feats=fname, **r))
    R = pd.DataFrame(rows).round(3)
    R.to_csv(W / "insar_model_comparison.csv", index=False)
rep.append("\nModel x feature-group (spatial block CV):\n" + R.to_string(index=False))
print("comparison done", flush=True)

# ---- ablation: all minus group ----
abl = []
for gname in ("env", "ahn4", "ahn6", "mls", "diffs", "anomaly"):
    f = [c for c in GROUPS["all"] if c not in GROUPS[gname]]
    r, *_ = cv(f, mname="hgb")
    abl.append(dict(drop=gname, **r)); print("ablation", gname, round(r["rho"], 3), flush=True)
rep.append("\nAblation (HGB, all minus group):\n" + pd.DataFrame(abl).round(3).to_string(index=False))

# ---- shuffled-target / shifted sanity check ----
rng = np.random.default_rng(0)
nul = []
for i in range(5):
    Dp = D.copy()
    idx = Dp.insar_vel.notna()
    Dp.loc[idx, "insar_vel"] = rng.permutation(Dp.loc[idx, "insar_vel"].values)
    r, *_ = cv(GROUPS["all"], mname="hgb", data=Dp)
    nul.append(r["rho"]); print("null", i, round(r["rho"], 3), flush=True)
rep.append(f"\nNull (shuffled target) HGB all-features rho: mean {np.mean(nul):.3f}, sd {np.std(nul):.3f}")

# ---- robustness: period swap ----
for a, b in (("insar_p1_vel_c", "insar_p2_vel_c"), ("insar_p2_vel_c", "insar_p1_vel_c")):
    d = D[D[a].notna() & D[b].notna() & (D.insar_npts >= 3)].reset_index(drop=True)
    pred = np.full(len(d), np.nan)
    for tr, te in GroupKFold(5).split(d, groups=d.block):
        m = models()["hgb"].fit(d.loc[tr, GROUPS["all"]], clipy(d[a].values)[tr])
        pred[te] = m.predict(d.loc[te, GROUPS["all"]])
    rep.append(f"Period swap train {a} -> evaluate vs {b}: rho {stats.spearmanr(pred, d[b])[0]:.3f} "
               f"(same-period rho {stats.spearmanr(pred, d[a])[0]:.3f}), upper bound p1-p2 rho "
               f"{stats.spearmanr(d[a], d[b])[0]:.3f}")

# ---- alternative target: |velocity| (instability magnitude) and strong-signal classification ----
D["insar_abs"] = D.insar_vel.abs()
r, *_ = cv(GROUPS["all"], target="insar_abs", mname="hgb")
rep.append(f"\nTarget |velocity| (HGB, all): {r}")

# ---- importance (best performing HGB, all features) ----
res, pred, y, d = cv(GROUPS["all"], mname="hgb")
m = models()["hgb"].fit(d[GROUPS["all"]], y, sample_weight=np.sqrt(d.insar_npts))
pi = permutation_importance(m, d[GROUPS["all"]], y, n_repeats=3, random_state=0, scoring="r2", n_jobs=1)
imp = pd.Series(pi.importances_mean, GROUPS["all"]).sort_values(ascending=False)
imp.to_csv(W / "insar_perm_importance.csv")
rep.append("\nTop permutation importances (in-sample, interpret cautiously):\n" + imp.head(12).round(4).to_string())
rep.append(f"\nOut-of-block HGB all: {res}")

# ---- plots ----
fig, ax = plt.subplots(1, 3, figsize=(20, 5))
ax[0].scatter(y, pred, s=6, alpha=.5); ax[0].plot([-3, 2], [-3, 2], "k--", lw=.7)
ax[0].set_xlabel("InSAR consensus vel (mm/yr, clipped)"); ax[0].set_ylabel("OOF prediction"); ax[0].set_title(f"HGB all: rho={res['rho']:.2f} R2={res['r2']:.2f}")
ax[1].plot(d.chainage_m, y, lw=.6, label="InSAR"); ax[1].plot(d.chainage_m, pred, lw=.6, label="OOF pred"); ax[1].legend(); ax[1].set_xlabel("chainage (m)")
imp.head(15)[::-1].plot.barh(ax=ax[2]); ax[2].set_title("permutation importance (R2 drop)")
plt.tight_layout(); plt.savefig(OUT / "14_insar_prediction.png", dpi=90); plt.close()
(W / "insar_report.txt").write_text("\n".join(rep), encoding="utf-8")
print("\n".join(rep))
