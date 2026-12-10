"""Step 2 (Option C): baseline stats + unsupervised signature discovery + anomaly detection."""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.preprocessing import RobustScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score
from sklearn.ensemble import IsolationForest
from sklearn.neural_network import MLPRegressor
from sklearn.impute import SimpleImputer

HERE = Path(__file__).resolve().parents[2]
W, OUT = HERE / "work", HERE / "outputs"
X = pd.read_csv(W / "sections_features.csv")
T = pd.read_csv(W / "targets.csv")
ch = X.chainage_m.values
rep = []

GEOM = ["roughness_m_r050cm_median", "planarity_r050cm_median", "linearity_r050cm_median", "verticality_r050cm_median",
        "surface_variation_r050cm_median", "signed_plane_residual_m_r050cm_median", "z_std", "roughness_m_r100cm_median",
        "planarity_r100cm_median", "surface_variation_r100cm_median", "signed_plane_residual_m_r100cm_median"]
SHAPE = ["zrel_core", "zrel_mid", "zrel_outer", "rough_core", "rough_mid", "rough_outer", "zrel_asym",
         "zrel_min_outer", "zrel_max_outer", "crown_slope", "planar_core", "lin_outer"]

def sensor_cols(s):
    return [f"{s}_{c}" for c in GEOM + SHAPE if f"{s}_{c}" in X]

def detrend(df, win=21):
    """Subtract rolling median along chainage (~100 m) to expose local departures from the systematic trend."""
    return df - df.rolling(win, center=True, min_periods=5).median()

def prep(cols, local=True):
    d = X[cols].copy()
    if local:
        d = detrend(d)
    d = d.replace([np.inf, -np.inf], np.nan)
    d = d.loc[:, d.notna().mean() > 0.9]
    Z = SimpleImputer(strategy="median").fit_transform(d)
    Z = RobustScaler().fit_transform(Z)
    return np.clip(Z, -8, 8), d.columns.tolist()

# ---- baseline stats: spatial autocorrelation / decorrelation length ----
def decorr_length(x, thr=1 / np.e, maxlag=100):
    x = pd.Series(x)
    for l in range(1, maxlag):
        if x.autocorr(l) < thr:
            return l * 5
    return maxlag * 5
rep.append("Decorrelation length (m) at 1/e of lag autocorr [5 m steps]:")
for c in ("ahn6_roughness_m_r050cm_median", "mls_roughness_m_r050cm_median", "ahn6_zrel_outer", "env_glg_center", "insar_vel"):
    s = X[c] if c in X else T[c]
    rep.append(f"  {c}: {decorr_length(s.interpolate())} m")
rep.append("=> use spatial blocks of >= 250 m for CV")

res = {}
for s in ("ahn4", "ahn6", "mls"):
    cols = sensor_cols(s)
    Z, names = prep(cols, local=True)
    pca = PCA(n_components=min(10, Z.shape[1])).fit(Z)
    P = pca.transform(Z)
    npc = int(np.searchsorted(np.cumsum(pca.explained_variance_ratio_), 0.85)) + 1
    P5 = P[:, :max(npc, 3)]
    sil = {}
    for k in range(2, 9):
        lab = KMeans(k, n_init=10, random_state=0).fit_predict(P5)
        sil[k] = silhouette_score(P5, lab)
    k = max(sil, key=sil.get)
    gm = GaussianMixture(k, covariance_type="full", random_state=0, n_init=3).fit(P5)
    lab = gm.predict(P5)
    # anomaly scores
    iso = -IsolationForest(n_estimators=400, random_state=0).fit(Z).score_samples(Z)
    mah = np.sqrt(((P5 / P5.std(axis=0)) ** 2).sum(axis=1))
    ae = MLPRegressor(hidden_layer_sizes=(32, 4, 32), max_iter=800, random_state=0, early_stopping=False).fit(Z, Z)
    rec = ((ae.predict(Z) - Z) ** 2).mean(axis=1)
    rz = np.abs(Z).mean(axis=1)  # mean robust-z across local-detrended features
    def rk(a): return stats.rankdata(a) / len(a)
    score = (rk(iso) + rk(mah) + rk(rec) + rk(rz)) / 4
    res[s] = dict(lab=lab, score=score, iso=iso, mah=mah, rec=rec, rz=rz, P=P, k=k, names=names, expl=pca.explained_variance_ratio_)
    rep.append(f"[{s}] features {len(names)}, PCs for 85%: {npc}, best k={k} (silhouette {sil[k]:.2f}), "
               f"cluster sizes {np.bincount(lab).tolist()}")

A = pd.DataFrame({"section_id": X.section_id, "chainage_m": ch})
for s, r in res.items():
    A[f"{s}_cluster"], A[f"{s}_anom"] = r["lab"], r["score"]
    for k_ in ("iso", "mah", "rec", "rz"):
        A[f"{s}_{k_}"] = r[k_]
A["anom_mean"] = A[[f"{s}_anom" for s in res]].mean(axis=1)
A["anom_all_top5"] = (A[[f"{s}_anom" for s in res]] > A[[f"{s}_anom" for s in res]].quantile(0.95)).all(axis=1)
A["anom_any_top5"] = (A[[f"{s}_anom" for s in res]] > A[[f"{s}_anom" for s in res]].quantile(0.95)).any(axis=1)
A["anom_n_sensors_top5"] = (A[[f"{s}_anom" for s in res]] > A[[f"{s}_anom" for s in res]].quantile(0.95)).sum(axis=1)

# change-points via rolling mean contrast on first 3 PCs
def changepoints(P, win=10, z=3.0):
    sc = np.zeros(len(P))
    for i in range(win, len(P) - win):
        a, b = P[i - win:i], P[i:i + win]
        sc[i] = np.linalg.norm((a.mean(0) - b.mean(0)) / (P.std(0) + 1e-9))
    pk = [i for i in range(win, len(P) - win) if sc[i] == sc[max(0, i - win):i + win].max() and sc[i] > sc[win:-win].mean() + z * sc[win:-win].std()]
    return sc, pk
for s, r in res.items():
    sc, pk = changepoints(r["P"][:, :3])
    A[f"{s}_cp_score"] = sc
    r["cp"] = pk
    rep.append(f"[{s}] change-points at chainage: {[int(ch[i]) for i in pk]}")

# ---- agreement across sensors ----
cm = A[[f"{s}_anom" for s in res]].corr("spearman")
rep.append("Anomaly score Spearman across sensors:\n" + cm.round(2).to_string())
ct = pd.crosstab(A.ahn6_cluster, A.mls_cluster)
from sklearn.metrics import adjusted_rand_score
rep.append(f"Cluster agreement ARI: ahn4-ahn6 {adjusted_rand_score(A.ahn4_cluster, A.ahn6_cluster):.2f}, "
           f"ahn6-mls {adjusted_rand_score(A.ahn6_cluster, A.mls_cluster):.2f}")

# ---- context: relation to InSAR / env ----
M = A.merge(T, on=["section_id", "chainage_m"]).merge(X[["section_id", "env_glg_center", "env_soil_5m_dominant"]], on="section_id")
M["insar_abs"] = M.insar_vel.abs()
rep.append("\nContext (Spearman, anomaly score vs InSAR |vel|, InSAR vel, GLG):")
for c in [f"{s}_anom" for s in res] + ["anom_mean"]:
    d = M[[c, "insar_abs", "insar_vel", "env_glg_center"]].dropna()
    rep.append(f"  {c}: |vel| {stats.spearmanr(d[c], d.insar_abs)[0]:+.2f}, vel {stats.spearmanr(d[c], d.insar_vel)[0]:+.2f}, "
               f"GLG {stats.spearmanr(d[c], d.env_glg_center)[0]:+.2f}")
for s in res:
    g_ = M.groupby(f"{s}_cluster").agg(n=("section_id", "size"), insar_vel=("insar_vel", "median"),
                                      insar_abs=("insar_abs", "median"), glg=("env_glg_center", "median"),
                                      soil5=("env_soil_5m_dominant", "mean"), anom=(f"{s}_anom", "mean")).round(2)
    kw = stats.kruskal(*[d.insar_vel.dropna() for _, d in M.groupby(f"{s}_cluster") if d.insar_vel.notna().sum() > 2])
    rep.append(f"\nClusters [{s}] (Kruskal on InSAR vel p={kw.pvalue:.3g}):\n{g_.to_string()}")
top = M[M.anom_n_sensors_top5 >= 2]
rep.append(f"\nSections flagged top-5% by >=2 sensors: {len(top)}; their InSAR |vel| median {top.insar_abs.median():.2f} vs all {M.insar_abs.median():.2f}")
top3 = M[M.anom_n_sensors_top5 == 3]
rep.append(f"Sections flagged by all 3 sensors: {len(top3)} at chainage {top3.chainage_m.astype(int).tolist()}")
A.to_csv(W / "signatures_anomalies.csv", index=False)

# ---- plots ----
fig, ax = plt.subplots(5, 1, figsize=(18, 14), sharex=True)
for s, c in zip(res, ("tab:blue", "tab:orange", "tab:green")):
    ax[0].plot(ch, A[f"{s}_anom"], lw=0.7, color=c, label=s)
ax[0].plot(ch, A.anom_mean, color="k", lw=1.2, label="mean"); ax[0].legend(ncol=4, fontsize=7); ax[0].set_ylabel("anomaly score (rank)")
for s, y in zip(res, (1, 2, 3)):
    ax[1].scatter(ch, np.full(len(ch), y), c=A[f"{s}_cluster"], cmap="tab10", s=8, marker="|")
    for i in res[s]["cp"]: ax[1].axvline(ch[i], color="k", lw=.4, alpha=.5)
ax[1].set_yticks([1, 2, 3]); ax[1].set_yticklabels(list(res)); ax[1].set_ylabel("cluster (lines = change-points)")
ax[2].plot(ch, T.insar_vel, lw=0.7, color="tab:red"); ax[2].set_ylabel("InSAR LOS vel (mm/yr, consensus)")
ax[3].plot(ch, X.env_glg_center, color="tab:cyan", lw=1); ax[3].set_ylabel("GLG depth (m)")
ax[4].plot(ch, T.ahn_dz, lw=0.7, color="tab:purple"); ax[4].set_ylabel("AHN6-AHN4 dz (m)"); ax[4].set_ylim(-0.4, 0.4)
ax[4].set_xlabel("chainage (m)")
for a in ax: a.grid(alpha=.2)
plt.tight_layout(); plt.savefig(OUT / "11_signatures_chainage.png", dpi=90); plt.close()

fig, ax = plt.subplots(1, 3, figsize=(18, 5))
for a, s in zip(ax, res):
    P = res[s]["P"]
    sc_ = a.scatter(P[:, 0], P[:, 1], c=A[f"{s}_anom"], cmap="magma_r", s=8)
    a.set_title(f"{s}: PCA (PC1 {res[s]['expl'][0]:.0%}, PC2 {res[s]['expl'][1]:.0%}), colour = anomaly"); plt.colorbar(sc_, ax=a)
plt.tight_layout(); plt.savefig(OUT / "12_signature_pca.png", dpi=90); plt.close()

# mean cross-track profile per cluster (MLS & AHN6)
tens = np.load(W / "profile_tensors.npz", allow_pickle=True)
mid = tens["mid"]
fig, ax = plt.subplots(2, 3, figsize=(18, 8))
for j, s in enumerate(res):
    Tz = tens[s][:, :, 0]; Tz = Tz - np.nanmedian(Tz[:, np.abs(mid) <= 1], axis=1, keepdims=True)
    Tr = tens[s][:, :, 2]
    for c_ in np.unique(res[s]["lab"]):
        sel = res[s]["lab"] == c_
        ax[0, j].plot(mid, np.nanmedian(Tz[sel], 0), label=f"c{c_} (n={sel.sum()})")
        ax[1, j].plot(mid, np.nanmedian(Tr[sel], 0))
    ax[0, j].set_title(f"{s}: median relative height profile"); ax[0, j].legend(fontsize=7); ax[1, j].set_title("median roughness r0.5")
    ax[0, j].set_ylim(-1.5, 0.5); ax[1, j].set_xlabel("cross-track (m)")
plt.tight_layout(); plt.savefig(OUT / "13_cluster_profiles.png", dpi=90); plt.close()

(W / "signatures_report.txt").write_text("\n".join(rep), encoding="utf-8")
print("\n".join(rep))
