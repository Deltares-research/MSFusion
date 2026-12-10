"""Step 5/6: spatial-block CV of point-level displacement-parameter models (GB, MLP) with ablations."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

HERE = Path(__file__).resolve().parents[2]
O = Path(r"P:\11212716-011-et-ms-fusion\1.Deventer_railway_data\ps_model")
D = pd.read_parquet(O / "points_features.parquet")
G = json.load(open(O / "feature_groups.json"))
TARGETS = ["trend", "accel", "ann_cos", "ann_sin"]
BLOCK_M = 300
D["block"] = (D.chainage // BLOCK_M).astype(int)
folds = list(GroupKFold(5).split(D, groups=D.block))

geom = [c for c in G["geom"] if c not in ("height",)] + ["los_east"]
D["los_east"] = D["los_east"] if "los_east" in D else 0
dist_only = ["cross", "abs_cross"]
sets = {}
nn = lambda cols: [c for c in cols if c.endswith("|nn")]
kw = lambda cols: [c for c in cols if c.endswith("|kw")]
sets["B0 distance only"] = dist_only
sets["B1 chainage only"] = ["chainage"]
sets["B2 chainage+distance"] = ["chainage", "cross", "abs_cross"]
sets["B3 geometry+quality"] = geom
sets["G+ahn (kernel links)"] = geom + kw(G["ahn"])
sets["G+mls (kernel links)"] = geom + kw(G["mls"])
sets["G+heli (kernel links)"] = geom + kw(G["heli"])
sets["G+env (kernel links)"] = geom + kw(G["env"])
sets["G+sig (kernel links)"] = geom + kw(G["sig"])
allkw = geom + kw(G["ahn"]) + kw(G["mls"]) + kw(G["heli"]) + kw(G["env"]) + kw(G["sig"])
sets["ALL kernel links"] = allkw
sets["ALL nearest-section only"] = geom + nn(G["ahn"]) + nn(G["mls"]) + nn(G["heli"]) + nn(G["env"]) + nn(G["sig"])
sets["ALL kernel, no distance"] = [c for c in allkw if c not in ("cross", "abs_cross", "link_d0", "link_dmean", "link_dcent0",
                                                                  "link_along0", "link_along_absmean", "w_eff_sections")]
for k, v in sets.items():
    sets[k] = [c for c in dict.fromkeys(v) if c in D]

Y = D[TARGETS].values
w_all = D.coh.values


def cv_hgb(cols, seed=0):
    pred = np.zeros_like(Y)
    for tr, te in folds:
        for j in range(len(TARGETS)):
            m = HistGradientBoostingRegressor(max_depth=4, learning_rate=0.05, max_iter=200, min_samples_leaf=30,
                                              l2_regularization=1.0, random_state=seed)
            m.fit(D.iloc[tr][cols], Y[tr, j], sample_weight=w_all[tr])
            pred[te, j] = m.predict(D.iloc[te][cols])
    return pred


def cv_mean():
    pred = np.zeros_like(Y)
    for tr, te in folds:
        for ds in D.dataset.unique():
            a = D.dataset.values[tr] == ds
            b = D.dataset.values[te] == ds
            pred[te[b]] = Y[tr][a].mean(0)
    return pred


def cv_mlp(cols, seed=0):
    pred = np.zeros_like(Y)
    for tr, te in folds:
        pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             MLPRegressor(hidden_layer_sizes=(64, 32), alpha=1e-1, max_iter=400, early_stopping=True, random_state=seed))
        sy = Y[tr].std(0)
        pipe.fit(D.iloc[tr][cols].replace([np.inf, -np.inf], np.nan), Y[tr] / sy)
        pred[te] = pipe.predict(D.iloc[te][cols].replace([np.inf, -np.inf], np.nan)) * sy
    return pred


def score(pred, mask=None):
    m = np.ones(len(D), bool) if mask is None else mask
    out = {}
    for j, t in enumerate(TARGETS):
        base = base_pred[:, j]
        out[f"skill_{t}"] = 1 - ((Y[m, j] - pred[m, j]) ** 2).sum() / ((Y[m, j] - base[m]) ** 2).sum()
        out[f"rho_{t}"] = spearmanr(Y[m, j], pred[m, j])[0]
    out["skill_mean"] = np.mean([out[f"skill_{t}"] for t in TARGETS])
    return out


def dt_r2(pred):
    """Share of the per-date displacement variance (detrended offset) explained by the predicted trend/accel/annual part."""
    num = den = 0.0
    for tag in D.dataset.unique():
        idx = np.where(D.dataset.values == tag)[0]
        z = np.load(O / f"clean_{tag}.npz")
        ts = z["ts_vert"][np.searchsorted(PT_idx[tag], np.arange(len(idx)))] if False else z["ts_vert"]
        t = z["t_yr"]; tc = t - t.mean()
        A = np.c_[tc, 0.5 * tc ** 2, np.cos(2 * np.pi * t), np.sin(2 * np.pi * t)]
        p = pred[idx][:, [0, 1, 2, 3]] @ A.T
        y = ts - ts.mean(1, keepdims=True)
        p = p - p.mean(1, keepdims=True)
        num += ((y - p) ** 2).sum(); den += ((y - base_pred[idx] @ A.T + (base_pred[idx] @ A.T).mean(1, keepdims=True)) ** 2).sum()
    return 1 - num / den


base_pred = cv_mean()
res, preds = [], {}
for name, cols in sets.items():
    p = cv_hgb(cols)
    preds[name] = p
    r = score(p); r.update(model="HGB", features=name, n_features=len(cols)); res.append(r)
    print(f"HGB  {name:30s} n={len(cols):3d} skill_mean={r['skill_mean']:+.3f} " +
          " ".join(f"{t}:{r['skill_'+t]:+.3f}" for t in TARGETS), flush=True)
for name in ("B3 geometry+quality", "ALL kernel links", "ALL nearest-section only"):
    p = cv_mlp(sets[name]); preds["MLP " + name] = p
    r = score(p); r.update(model="MLP", features=name, n_features=len(sets[name])); res.append(r)
    print(f"MLP  {name:30s} skill_mean={r['skill_mean']:+.3f} " + " ".join(f"{t}:{r['skill_'+t]:+.3f}" for t in TARGETS), flush=True)

R = pd.DataFrame(res)
R.to_csv(HERE / "work" / "ps_model_results.csv", index=False)

# skill by distance bin for the main configurations
bins = pd.cut(D.absdist, [0, 2, 5, 7.5, 15, 30])
rows = []
for name in ("B3 geometry+quality", "ALL kernel links", "ALL nearest-section only", "MLP ALL kernel links"):
    for b in bins.cat.categories:
        s = score(preds[name], (bins == b).values)
        rows.append(dict(config=name, bin=str(b), n=int((bins == b).sum()), skill_mean=s["skill_mean"], skill_trend=s["skill_trend"]))
RB = pd.DataFrame(rows)
RB.to_csv(HERE / "work" / "ps_model_by_distance.csv", index=False)
print(RB.round(3).to_string())

# ---- figures
fig, ax = plt.subplots(1, 2, figsize=(20, 7), gridspec_kw={"width_ratios": [1.3, 1]})
Rh = R.copy(); Rh["label"] = Rh.model + " | " + Rh.features
M = Rh.set_index("label")[[f"skill_{t}" for t in TARGETS]]
M.columns = TARGETS
im = ax[0].imshow(M.values, cmap="RdBu_r", vmin=-0.3, vmax=0.3, aspect="auto")
ax[0].set_xticks(range(4)); ax[0].set_xticklabels(TARGETS); ax[0].set_yticks(range(len(M))); ax[0].set_yticklabels(M.index, fontsize=8)
for i in range(M.shape[0]):
    for j in range(4):
        ax[0].text(j, i, f"{M.values[i, j]:+.2f}", ha="center", va="center", fontsize=7)
ax[0].set_title("Block-CV skill vs track-mean baseline (1 = perfect, 0 = no better than mean, <0 worse)")
plt.colorbar(im, ax=ax[0], shrink=0.6)
for name, g in RB.groupby("config"):
    ax[1].plot(range(len(g)), g.skill_mean, "o-", label=name)
ax[1].set_xticks(range(5)); ax[1].set_xticklabels(RB.bin.unique()); ax[1].axhline(0, color="k", lw=0.5)
ax[1].set_xlabel("distance to track (m)"); ax[1].set_ylabel("mean skill (4 parameters)"); ax[1].legend(fontsize=7)
ax[1].set_title("Skill by distance to the track")
plt.tight_layout(); plt.savefig(HERE / "outputs" / "36_ps_model_skill.png", dpi=100); plt.close()

best = R[R.model == "HGB"].sort_values("skill_mean").iloc[-1].features
fig, ax = plt.subplots(2, 4, figsize=(20, 9))
for j, t in enumerate(TARGETS):
    for i, name in enumerate(("B3 geometry+quality", best)):
        a = ax[i, j]
        a.scatter(Y[:, j], preds[name][:, j], s=3, alpha=0.3)
        lim = np.percentile(Y[:, j], [1, 99]); a.plot(lim, lim, "k--", lw=0.8); a.set_xlim(lim); a.set_ylim(lim)
        a.set_title(f"{t} | {name}\nrho={spearmanr(Y[:, j], preds[name][:, j])[0]:.2f}", fontsize=8)
        a.set_xlabel("observed"); a.set_ylabel("predicted (held-out blocks)")
plt.tight_layout(); plt.savefig(HERE / "outputs" / "37_ps_pred_vs_obs.png", dpi=100); plt.close()

# ---- permutation importance (block-wise, held-out) for the best HGB config, grouped
def perm_importance(cols, groups, seed=0, reps=3):
    rng = np.random.default_rng(seed)
    base = cv_hgb(cols)
    b = score(base)["skill_mean"]
    out = {}
    models = []
    for tr, te in folds:
        ms = []
        for j in range(4):
            m = HistGradientBoostingRegressor(max_depth=4, learning_rate=0.05, max_iter=200, min_samples_leaf=30,
                                              l2_regularization=1.0, random_state=seed)
            m.fit(D.iloc[tr][cols], Y[tr, j], sample_weight=w_all[tr]); ms.append(m)
        models.append(ms)
    for gname, gcols in groups.items():
        drops = []
        for _ in range(reps):
            pred = np.zeros_like(Y)
            for (tr, te), ms in zip(folds, models):
                Xte = D.iloc[te][cols].copy()
                idx = rng.permutation(len(te))
                Xte[gcols] = Xte[gcols].values[idx]
                for j in range(4):
                    pred[te, j] = ms[j].predict(Xte)
            drops.append(b - score(pred)["skill_mean"])
        out[gname] = float(np.mean(drops))
    return b, out

cols = sets[best]
grp = {"distance/link geometry": [c for c in cols if c in ("cross", "abs_cross") or c.startswith("link_") or c == "w_eff_sections"],
       "chainage": ["chainage"],
       "quality (coh, amp, rmse, inc)": [c for c in ("coh", "ampdisp", "rmse", "inc", "los_up", "los_east") if c in cols],
       "height / h_above_ground": [c for c in ("h_above_ground",) if c in cols]}
for gname in ("ahn", "mls", "heli", "env", "sig"):
    gc = [c for c in cols if c in G[gname]]
    if gc:
        grp[gname + " features"] = gc
grp = {k: v for k, v in grp.items() if v}
b, imp = perm_importance(cols, grp)
print("best config:", best, "skill", round(b, 3)); print({k: round(v, 3) for k, v in imp.items()})
pd.Series(imp).to_csv(HERE / "work" / "ps_group_importance.csv")
fig, a = plt.subplots(figsize=(9, 4.5))
s = pd.Series(imp).sort_values()
a.barh(s.index, s.values, color="navy"); a.axvline(0, color="k", lw=0.5)
a.set_xlabel("drop in mean block-CV skill when group is permuted"); a.set_title(f"Group permutation importance ({best})", fontsize=9)
plt.tight_layout(); plt.savefig(HERE / "outputs" / "38_ps_group_importance.png", dpi=100); plt.close()
