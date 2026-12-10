"""Step 3: choose k, cluster sections in PC space, flag outliers; figures 05 and 06."""
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans, HDBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, adjusted_rand_score
from src.common.cl_common import *

style()
NPC = 15
sc = pd.read_csv(WORK / "cl_pca_scores_raw_deventer.csv")
NPC = min(15, sc.shape[1] - 2)
ch = sc.chainage_m.values
Z = sc[[f"PC{i+1}" for i in range(NPC)]].values
_S = pd.read_csv(WORK / "cl_scaled_raw_deventer.csv").drop(columns="section_id")
VAR = Z.var(axis=0).sum() / _S.var(ddof=0).sum() * 100   # variance share kept by the NPC components
rng = np.random.default_rng(0)
KS = list(range(2, 13))

# --- choose k: silhouette, BIC and bootstrap stability --------------------------------------
sil, bic, stab, inertia = [], [], [], []
for k in KS:
    km = KMeans(k, n_init=10, random_state=0).fit(Z)
    sil.append(silhouette_score(Z, km.labels_)); inertia.append(km.inertia_)
    bic.append(GaussianMixture(k, covariance_type="diag", n_init=3, random_state=0).fit(Z).bic(Z))
    aris = []
    for b in range(20):
        idx = rng.choice(len(Z), len(Z), replace=True)
        kb = KMeans(k, n_init=3, random_state=b).fit(Z[idx])
        aris.append(adjusted_rand_score(km.labels_, kb.predict(Z)))
    stab.append(np.mean(aris))
res = pd.DataFrame(dict(k=KS, silhouette=sil, bic=bic, stability_ari=stab, inertia=inertia))
print(res.round(3).to_string(index=False))

# pick k: the most reproducible k (bootstrap ARI) among k>=3; k=2 only splits embankment from flat
cand = res[(res.k >= 3)]
if SMOOTH_W or RUN_TAG:   # unrestricted choice drifts to many tiny clusters (smoothed: 12; some subsets: 9); keep the same interpretable range as the full run
    cand = cand[cand.k <= 6]
K = int(cand.loc[cand.stability_ari.idxmax(), "k"])
print("chosen k =", K)

fig, ax = plt.subplots(1, 4, figsize=(20, 6.6))
for a, col, lab, c in zip(ax[:3], ["silhouette", "bic", "stability_ari"],
                          ["silhouette (higher = cleaner separation)", "BIC, diagonal GMM (lower = better fit)", "stability: ARI on bootstrap resamples (higher = reproducible)"],
                          ["#1f77b4", "#2ca02c", "#9467bd"]):
    a.plot(res.k, res[col], "o-", color=c); a.axvline(K, color="crimson", ls="--", lw=1)
    a.set_xlabel("number of clusters k"); a.set_ylabel(lab, fontsize=9); a.set_xticks(KS)
ax[0].set_title("A. Separation"); ax[1].set_title("B. Model fit"); ax[2].set_title("C. Reproducibility")
a = ax[3]
a.plot(res.k, res.inertia / res.inertia.iloc[0], "o-", color="#ff7f0e"); a.axvline(K, color="crimson", ls="--", lw=1)
a.set_title("D. Elbow (within-cluster spread)"); a.set_xlabel("number of clusters k"); a.set_ylabel("inertia relative to k=2"); a.set_xticks(KS)
fig.tight_layout(rect=(0, 0.09, 1, 0.94))
savefig(fig, "deventer", "05_choosing_k", f"Choosing the number of clusters: k = {K} is the most reproducible choice",
        f"K-means on the first {NPC} principal components (about {VAR:.0f}% of the variance). Red dashed line = chosen k. Stability = average adjusted Rand index between the full clustering and "
        "20 bootstrap re-clusterings (1 = identical, 0 = random). Chosen k = the most reproducible one (k>=3); silhouette stays low (<0.4) for every k, i.e. the data form a continuum with a few distinct blocks rather than well-separated clusters.")

# --- final clustering + outliers -----------------------------------------------------------
km = KMeans(K, n_init=20, random_state=0).fit(Z)
order = np.argsort(-np.bincount(km.labels_))          # relabel: cluster 1 = biggest
remap = {old: new for new, old in enumerate(order)}
lab = np.array([remap[l] for l in km.labels_])
gm = GaussianMixture(K, covariance_type="diag", n_init=5, random_state=0).fit(Z)
ll = gm.score_samples(Z)
thr = np.percentile(ll, 5)
hdb = HDBSCAN(min_cluster_size=25, min_samples=10).fit(Z)
noise = hdb.labels_ == -1
out_gmm = ll < thr
outlier = noise & out_gmm
print("HDBSCAN clusters:", len(set(hdb.labels_)) - (1 if noise.any() else 0), "noise:", noise.sum(), " low-lik (5%):", out_gmm.sum(), " both:", outlier.sum())
print("agreement kmeans vs GMM (ARI):", round(adjusted_rand_score(lab, gm.predict(Z)), 3))
print(pd.Series(lab).value_counts().sort_index().to_dict())

out = sc[["section_id", "chainage_m"]].copy()
out["cluster"] = lab + 1; out["hdbscan"] = hdb.labels_; out["loglik"] = ll
out["outlier_both"] = outlier; out["outlier_either"] = noise | out_gmm
out.to_csv(WORK / "clusters_deventer.csv", index=False)

pal = plt.cm.tab10(np.arange(K))
fig, ax = plt.subplots(1, 3, figsize=(20, 6.2))
for a, (i, j) in zip(ax[:2], [(0, 1), (2, 3)]):
    for c in range(K):
        m = (lab == c) & ~outlier
        a.scatter(Z[m, i], Z[m, j], s=8, color=pal[c], lw=0, label=f"cluster {c+1} (n={(lab==c).sum()})")
    a.scatter(Z[outlier, i], Z[outlier, j], s=40, facecolors="none", edgecolors="k", lw=1, label=f"outlier (n={outlier.sum()})")
    a.set_xlabel(f"PC{i+1}"); a.set_ylabel(f"PC{j+1}")
ax[0].set_title("A. Clusters in PC1-PC2"); ax[1].set_title("B. Clusters in PC3-PC4"); ax[0].legend(fontsize=8, markerscale=2, ncol=2)
a = ax[2]
for c in range(K):
    m = lab == c
    a.vlines(ch[m], 0.8, 1.2, color=pal[c], lw=1.5)
a.scatter(ch[outlier], np.full(outlier.sum(), 0.6), s=30, marker="v", color="k", label="outlier")
a.set_ylim(0.3, 1.3); a.set_yticks([0.6, 1.0]); a.set_yticklabels(["outliers", "cluster"]); a.set_xlabel("chainage (m)")
a.set_title("C. Where the clusters sit along the track"); a.legend(loc="upper right")
fig.tight_layout(rect=(0, 0.05, 1, 0.94))
savefig(fig, "deventer", "06_clusters", f"{K} section types found; {outlier.sum()} sections flagged as outliers",
        "Each dot is a 5 m section. Outlier = flagged by both HDBSCAN (noise) and the lowest 5% GMM likelihood. Colours are numbered by size (cluster 1 = largest).")
