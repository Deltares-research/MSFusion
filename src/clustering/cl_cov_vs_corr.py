"""Deventer: PCA on the covariance matrix (as used) vs on the correlation matrix of the same scaled data."""
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from src.common.cl_common import *

style()
S = pd.read_csv(WORK / "cl_scaled_raw_deventer.csv").drop(columns=["section_id"])
cl = pd.read_csv(WORK / "clusters_deventer.csv")
A = S.values - S.values.mean(0)


def pca(M):
    w, V = np.linalg.eigh(M)
    o = np.argsort(w)[::-1]
    return w[o], V[:, o]


wc, Vc = pca(np.cov(A.T))
sd = A.std(0, ddof=1); keep = sd > 1e-12
wr, Vr = pca(np.corrcoef(A[:, keep].T))
Zc = A @ Vc
Zr = (A[:, keep] / sd[keep]) @ Vr
vc, vr = wc / wc.sum(), wr / wr.sum()

n = 15
cos = np.array([abs(np.dot(Vc[keep, i], Vr[:, i]) / np.linalg.norm(Vc[keep, i])) for i in range(n)])   # approximate, loadings live in different scales
# score agreement is more meaningful: |corr| of section scores, PC by PC
sc = np.array([abs(np.corrcoef(Zc[:, i], Zr[:, i])[0, 1]) for i in range(n)])
# subspace similarity of the first 15 PCs (mean squared cosine of principal angles)
Q1, _ = np.linalg.qr(Zc[:, :n]); Q2, _ = np.linalg.qr(Zr[:, :n])
sub = np.linalg.svd(Q1.T @ Q2, compute_uv=False)
print("subspace cos (min/mean):", sub.min().round(3), sub.mean().round(3))
print("score |r| per PC:", sc.round(3))
k = int(cl.cluster.dropna().nunique())
lab_c = KMeans(k, n_init=20, random_state=0).fit_predict(Zc[:, :n])
lab_r = KMeans(k, n_init=20, random_state=0).fit_predict(Zr[:, :n])
ari_cc = adjusted_rand_score(cl.cluster.fillna(-1), lab_c)
ari = adjusted_rand_score(lab_c, lab_r); ari_ref = adjusted_rand_score(cl.cluster.fillna(-1), lab_r)
print(f"k={k} ARI cov vs corr clusters={ari:.3f}; cov vs saved={ari_cc:.3f}; corr vs saved={ari_ref:.3f}")
print("PCs for 90%: cov", int(np.searchsorted(np.cumsum(vc), .9) + 1), "corr", int(np.searchsorted(np.cumsum(vr), .9) + 1))
print("PC1-3 var cov", (vc[:3] * 100).round(1), "corr", (vr[:3] * 100).round(1))

fig, ax = plt.subplots(1, 3, figsize=(20, 6.4))
x = np.arange(1, 41)
ax[0].plot(x, np.cumsum(vc)[:40] * 100, "o-", color="#1f77b4", label="covariance (used)")
ax[0].plot(x, np.cumsum(vr)[:40] * 100, "s--", color="#d62728", label="correlation")
ax[0].axhline(90, color="grey", lw=1, ls=":")
ax[0].set(xlabel="number of PCs", ylabel="cumulative explained variance (%)", title="A. Variance explained")
ax[0].legend(fontsize=13)
ax[1].bar(np.arange(1, n + 1), sc * 100, color="#2ca02c")
ax[1].set(xlabel="principal component", ylabel="|correlation of section scores| (%)", title="B. Same axes? Scores, PC by PC", ylim=(0, 105))
ax[1].set_xticks(range(1, n + 1))
for i, v in enumerate(sc): ax[1].text(i + 1, v * 100 + 1, f"{v*100:.0f}", ha="center", fontsize=10)
ax[2].bar(["cov vs corr\nclusters", "cov vs saved\nclusters", "corr vs saved\nclusters"], [ari, ari_cc, ari_ref], color=["#9467bd", "#1f77b4", "#d62728"])
ax[2].set(ylabel="adjusted Rand index (1 = identical)", title=f"C. Same clusters? (k-means, k={k})", ylim=(0, 1.08))
for i, v in enumerate([ari, ari_cc, ari_ref]): ax[2].text(i, v + .02, f"{v:.2f}", ha="center", fontsize=13)
for a in ax:
    a.title.set_fontsize(15); a.tick_params(labelsize=12); a.xaxis.label.set_size(13); a.yaxis.label.set_size(13)
fig.tight_layout(rect=(0, 0.1, 1, 0.94))
savefig(fig, "deventer", "13c_cov_vs_corr_pca", "Does it matter whether PCA uses covariance or correlation?",
        f"Same scaled data, two PCAs. Covariance keeps each feature's spread (our choice); correlation gives every feature unit variance. Subspace similarity of the first {n} PCs: mean cosine {sub.mean():.2f}, minimum {sub.min():.2f} (1 = identical). "
        "Clusters are k-means on the first 15 PCs.")
