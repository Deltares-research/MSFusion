"""Step 4 (Options E + F): translate AHN4/AHN6 features -> MLS (richest cloud) and test sensor transfer of signatures.

Note: per-point feature files (features/...) are not in the delivery dir, so density-matched MLS degradation
at point level is not possible; density effects are assessed by stratifying bin-level errors by point counts.
"""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import HistGradientBoostingRegressor as HGB, HistGradientBoostingClassifier as HGC
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.impute import SimpleImputer
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.ensemble import IsolationForest
from sklearn.metrics import adjusted_rand_score, r2_score

HERE = Path(__file__).resolve().parents[2]
W, OUT = HERE / "work", HERE / "outputs"
rep = []
tz = np.load(W / "profile_tensors.npz", allow_pickle=True)
chan, mid = list(tz["chan"]), tz["mid"]
X = pd.read_csv(W / "sections_features.csv")
A = pd.read_csv(W / "signatures_anomalies.csv")
blk = (X.chainage_m // 500).astype(int).values
NS, NB = len(X), len(mid)

# ---------- F1: profile-bin translation AHN4+AHN6 -> MLS ----------
GEO = ["roughness_m_r050cm_median", "planarity_r050cm_median", "linearity_r050cm_median",
       "verticality_r050cm_median", "surface_variation_r050cm_median", "signed_plane_residual_m_r050cm_median"]
ci = {c: chan.index(c) for c in chan}

def bin_frame(s):
    T = tz[s]
    z = T[:, :, ci["z_median"]]
    zrel = z - np.nanmedian(z[:, np.abs(mid) <= 1], axis=1, keepdims=True)
    cols = {f"{s}_{g}": T[:, :, ci[g]] for g in GEO}
    cols[f"{s}_zrel"] = zrel
    cols[f"{s}_logn"] = np.log1p(T[:, :, ci["n_points"]])
    return cols

F = {}
for s in ("ahn4", "ahn6"):
    F.update(bin_frame(s))
M = bin_frame("mls")
# neighbouring-bin context (+-1 bin) for the AHN6 roughness/planarity
for g in ("roughness_m_r050cm_median", "planarity_r050cm_median"):
    a = F[f"ahn6_{g}"]
    F[f"ahn6_{g}_prev"] = np.pad(a, ((0, 0), (1, 0)), constant_values=np.nan)[:, :-1]
    F[f"ahn6_{g}_next"] = np.pad(a, ((0, 0), (0, 1)), constant_values=np.nan)[:, 1:]
F["pos_abs"] = np.broadcast_to(np.abs(mid), (NS, NB)).copy()
F["pos_signed"] = np.broadcast_to(mid, (NS, NB)).copy()
grp = np.broadcast_to(blk[:, None], (NS, NB)).ravel()
Xb = pd.DataFrame({k: v.ravel() for k, v in F.items()})
TARGETS = [f"mls_{g}" for g in GEO]
Yb = pd.DataFrame({k: M[k].ravel() for k in TARGETS})
ok = np.isfinite(Yb).all(axis=1).values & (np.exp(M["mls_logn"].ravel()) > 20)
Xb, Yb, gb = Xb[ok].reset_index(drop=True), Yb[ok].reset_index(drop=True), grp[ok]
mls_n = np.expm1(M["mls_logn"].ravel())[ok]
rep.append(f"F1 profile-bin translation: {len(Xb)} bins, {Xb.shape[1]} input features, targets {len(TARGETS)}")

rows, oof_bin = [], {}
for t in TARGETS:
    base = t.replace("mls_", "")
    y = Yb[t].values
    pred = {"identity(AHN6)": Xb[f"ahn6_{base}"].values, "ridge": np.full(len(y), np.nan), "hgb": np.full(len(y), np.nan)}
    for tr, te in GroupKFold(5).split(Xb, y, gb):
        r = make_pipeline(SimpleImputer(strategy="median"), RobustScaler(), RidgeCV(alphas=np.logspace(-1, 3, 9))).fit(Xb.iloc[tr], y[tr])
        pred["ridge"][te] = r.predict(Xb.iloc[te])
        h = HGB(max_depth=5, learning_rate=0.08, max_iter=200, min_samples_leaf=50, random_state=0).fit(Xb.iloc[tr], y[tr])
        pred["hgb"][te] = h.predict(Xb.iloc[te])
    oof_bin[t] = pred["hgb"]
    for k, p in pred.items():
        m = np.isfinite(p)
        rows.append(dict(target=base, method=k, rho=stats.spearmanr(p[m], y[m])[0], r2=r2_score(y[m], p[m])))
R1 = pd.DataFrame(rows).round(3)
rep.append("\nF1 results (spatial block CV; r2 of identity reflects sensor scale mismatch):\n" +
           R1.pivot(index="target", columns="method", values=["rho", "r2"]).round(2).to_string())

# error vs density (HGB abs error of roughness vs MLS and AHN bin point counts)
t = "mls_roughness_m_r050cm_median"
err = np.abs(oof_bin[t] - Yb[t].values)
ahn_n = np.expm1(Xb["ahn6_logn"].values)
q = pd.qcut(ahn_n, 4, duplicates="drop")
rep.append("\nF1 abs error (roughness) by AHN6 bin point-count quartile:\n" + pd.Series(err).groupby(q, observed=True).median().round(4).to_string())
q2 = pd.qcut(mls_n, 4, duplicates="drop")
rep.append("by MLS bin point-count quartile:\n" + pd.Series(err).groupby(q2, observed=True).median().round(4).to_string())
cp = pd.Series(err).groupby(np.abs(Xb["pos_abs"].values) // 2.5 * 2.5).median().round(4)
rep.append("by |cross-track| (m):\n" + cp.to_string())

# ---------- F2: section-level translation of signature features ----------
SH = ["zrel_core", "zrel_mid", "zrel_outer", "rough_core", "rough_mid", "rough_outer", "zrel_asym", "zrel_min_outer",
      "zrel_max_outer", "crown_slope", "planar_core", "lin_outer"]
SEC = [f"{c}" for c in GEO[:5]] + ["roughness_m_r100cm_median", "planarity_r100cm_median", "surface_variation_r100cm_median",
                                    "signed_plane_residual_m_r100cm_median", "z_std"]
SEC = [c for c in SEC if f"mls_{c}" in X and f"ahn6_{c}" in X]
FEATS = SEC + SH
def det(df, win=21): return df - df.rolling(win, center=True, min_periods=5).median()
inp = [f"{s}_{c}" for s in ("ahn4", "ahn6") for c in FEATS]
Xs = X[inp]
oof_sec = pd.DataFrame(index=X.index, columns=[f"mls_{c}" for c in FEATS], dtype=float)
res = []
for c in FEATS:
    y = X[f"mls_{c}"].values
    m = np.isfinite(y)
    p = np.full(len(y), np.nan)
    for tr, te in GroupKFold(5).split(Xs, y, blk):
        trm = tr[m[tr]]
        h = HGB(max_depth=3, learning_rate=0.05, max_iter=200, min_samples_leaf=20, random_state=0).fit(Xs.iloc[trm], y[trm])
        p[te] = h.predict(Xs.iloc[te])
    oof_sec[f"mls_{c}"] = p
    idn = X[f"ahn6_{c}"].values
    # local (detrended) agreement is what matters for anomaly signatures
    dy, dp, di = det(pd.Series(y)), det(pd.Series(p)), det(pd.Series(idn))
    mm = np.isfinite(dy) & np.isfinite(dp) & np.isfinite(di)
    res.append(dict(feature=c, rho_identity=stats.spearmanr(idn[m], y[m])[0], rho_hgb=stats.spearmanr(p[m], y[m])[0],
                    rho_local_identity=stats.spearmanr(di[mm], dy[mm])[0], rho_local_hgb=stats.spearmanr(dp[mm], dy[mm])[0]))
R2 = pd.DataFrame(res).round(2)
R2.to_csv(W / "translation_section_results.csv", index=False)
rep.append("\nF2 section-level translation (Spearman vs real MLS; 'local' = after removing 100 m trend):\n" + R2.to_string(index=False))
rep.append(f"Mean rho: identity {R2.rho_identity.mean():.2f} -> HGB {R2.rho_hgb.mean():.2f}; "
           f"local identity {R2.rho_local_identity.mean():.2f} -> local HGB {R2.rho_local_hgb.mean():.2f}")

# ---------- E: signature transfer MLS -> AHN ----------
def prep_fit(cols, df):
    d = det(df[cols])
    imp = SimpleImputer(strategy="median").fit(d); sc = RobustScaler().fit(imp.transform(d))
    return imp, sc
def prep_apply(cols, df, imp, sc):
    return np.clip(sc.transform(imp.transform(det(df[cols]))), -8, 8)
mls_cols = [f"mls_{c}" for c in FEATS]
imp, sc = prep_fit(mls_cols, X)
Zm = prep_apply(mls_cols, X, imp, sc)
pca = PCA(8).fit(Zm); Pm = pca.transform(Zm)
k = int(A.mls_cluster.nunique())
gm = GaussianMixture(k, random_state=0, n_init=3).fit(Pm)
iso = IsolationForest(n_estimators=300, random_state=0).fit(Zm)
lab_m, sc_m = gm.predict(Pm), -iso.score_samples(Zm)
def evaluate(name, Xin):
    # Xin: dataframe with mls_* columns (translated or raw AHN renamed)
    Z = prep_apply(mls_cols, Xin, imp, sc)
    lab, an = gm.predict(pca.transform(Z)), -iso.score_samples(Z)
    ari = adjusted_rand_score(lab_m, lab)
    acc = max((lab == lab_m).mean(), (lab != lab_m).mean()) if k == 2 else (lab == lab_m).mean()
    top = an > np.quantile(an, 0.9); topm = sc_m > np.quantile(sc_m, 0.9)
    prec = (top & topm).sum() / max(top.sum(), 1)
    return dict(input=name, ARI=ari, label_agree=acc, anom_rho=stats.spearmanr(an, sc_m)[0], top10_precision=prec)
raw6 = X[[f"ahn6_{c}" for c in FEATS]].rename(columns=lambda c: c.replace("ahn6_", "mls_"))
raw4 = X[[f"ahn4_{c}" for c in FEATS]].rename(columns=lambda c: c.replace("ahn4_", "mls_"))
rows_e = [evaluate("MLS (self, reference)", X), evaluate("AHN6 raw -> MLS model", raw6), evaluate("AHN4 raw -> MLS model", raw4),
          evaluate("AHN4+AHN6 translated (F2) -> MLS model", oof_sec)]
# supervised signature transfer: predict MLS cluster from AHN features (block CV), raw vs with translation
y = lab_m
for name, cols_ in (("classifier on AHN4+AHN6", Xs), ("classifier on translated", oof_sec)):
    p = np.zeros(len(y))
    for tr, te in GroupKFold(5).split(cols_, y, blk):
        c = HGC(max_depth=3, learning_rate=0.05, max_iter=150, random_state=0).fit(det(cols_).iloc[tr], y[tr])
        p[te] = c.predict(det(cols_).iloc[te])
    rows_e.append(dict(input=name, ARI=adjusted_rand_score(y, p), label_agree=(p == y).mean(), anom_rho=np.nan, top10_precision=np.nan))
E = pd.DataFrame(rows_e).round(2)
E.to_csv(W / "signature_transfer.csv", index=False)
rep.append("\nE: signature transfer (MLS-trained signatures/anomaly model applied to AHN features):\n" + E.to_string(index=False))

# ---------- plots ----------
fig, ax = plt.subplots(1, 3, figsize=(18, 5))
for a, g in zip(ax, ("roughness_m_r050cm_median", "planarity_r050cm_median", "surface_variation_r050cm_median")):
    t = f"mls_{g}"; a.hexbin(oof_bin[t], Yb[t].values, gridsize=60, bins="log", cmap="viridis")
    lim = [min(oof_bin[t].min(), Yb[t].min()), max(oof_bin[t].max(), Yb[t].max())]; a.plot(lim, lim, "w--", lw=.7)
    rr = R1[(R1.target == g) & (R1.method == "hgb")].iloc[0]
    a.set_title(f"{g}\nHGB AHN->MLS bin-level rho={rr.rho:.2f}"); a.set_xlabel("predicted (from AHN)"); a.set_ylabel("MLS")
plt.tight_layout(); plt.savefig(OUT / "15_translation_bins.png", dpi=90); plt.close()
fig, ax = plt.subplots(figsize=(10, 5))
x = np.arange(len(R2)); ax.bar(x - .2, R2.rho_local_identity, .4, label="AHN6 raw (local)"); ax.bar(x + .2, R2.rho_local_hgb, .4, label="translated HGB (local)")
ax.set_xticks(x); ax.set_xticklabels(R2.feature, rotation=75, fontsize=7); ax.set_ylabel("Spearman vs MLS (detrended)"); ax.legend()
plt.tight_layout(); plt.savefig(OUT / "16_translation_section.png", dpi=90); plt.close()
(W / "transfer_report.txt").write_text("\n".join(rep), encoding="utf-8")
print("\n".join(rep))
