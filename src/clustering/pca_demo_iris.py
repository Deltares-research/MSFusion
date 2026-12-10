"""PCA step by step on the Iris dataset (OpenML id 61). One figure per step; species only used for colour."""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

OUT = Path(__file__).resolve().parents[2] / "pca_demo"
OUT.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 12, "axes.titleweight": "bold", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "savefig.dpi": 200})

try:
    from sklearn.datasets import fetch_openml
    d = fetch_openml(data_id=61, as_frame=True)
    X, y = d.data, d.target.astype(str)
    src = "OpenML id 61"
except Exception as e:
    from sklearn.datasets import load_iris
    d = load_iris(as_frame=True); X, y = d.data, d.target_names[d.target].astype(str); y = pd.Series(y)
    src = "sklearn copy of Iris (OpenML offline)"
print("data:", src, X.shape)
names = [c.replace("sepal", "sepal ").replace("petal", "petal ").replace("length", "length").strip() for c in X.columns]
species = sorted(y.unique())
col = dict(zip(species, ["#1f77b4", "#ff7f0e", "#2ca02c"]))
cc = y.map(col).values
A = X.values.astype(float)


def save(fig, name, title, cap):
    fig.suptitle(title, fontsize=16, fontweight="bold", x=0.01, ha="left")
    fig.text(0.01, 0.0, cap, fontsize=10.5, color="#444", va="top", wrap=True)
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", facecolor="white"); plt.close(fig); print("saved", name)


def legend(ax):
    for s in species:
        ax.scatter([], [], color=col[s], label=s)
    ax.legend(fontsize=9)


# 0 raw data
fig, ax = plt.subplots(4, 4, figsize=(13, 12))
for i in range(4):
    for j in range(4):
        a = ax[i, j]
        if i == j:
            a.hist(A[:, i], bins=20, color="#888")
        else:
            a.scatter(A[:, j], A[:, i], c=cc, s=12)
        if i == 3: a.set_xlabel(names[j])
        if j == 0: a.set_ylabel(names[i])
fig.tight_layout(rect=(0, 0.04, 1, 0.95)); legend(ax[0, 1])
save(fig, "00_raw_data", "Step 0: the raw data - 150 flowers, 4 measurements (cm)",
     "Several features move together (petal length and width, for example), so they carry overlapping information. The features also have different ranges and spreads. Colours show species and are not used by PCA.")

# 1 standardize
mu, sd = A.mean(0), A.std(0, ddof=1)
Z = (A - mu) / sd
fig, ax = plt.subplots(1, 2, figsize=(14, 5.5))
ax[0].boxplot(A, tick_labels=names); ax[0].set_title("Before: different means and spreads"); ax[0].set_ylabel("cm")
ax[1].boxplot(Z, tick_labels=names); ax[1].set_title("After: mean 0, std 1 for every feature"); ax[1].set_ylabel("standard deviations")
for a in ax: a.tick_params(axis="x", rotation=15)
fig.tight_layout(rect=(0, 0.06, 1, 0.94))
save(fig, "01_standardize", "Step 1: standardize - subtract the mean, divide by the standard deviation",
     "Without this, features with large numbers (or large spread) would dominate the components. In the track project we use a robust version (median and IQR) because of outliers such as masts.")

# 2 covariance
C = np.cov(Z.T)
fig, ax = plt.subplots(figsize=(7.5, 6.5))
im = ax.imshow(C, cmap="RdBu_r", vmin=-1, vmax=1); ax.grid(False)
ax.set_xticks(range(4)); ax.set_xticklabels(names, rotation=20); ax.set_yticks(range(4)); ax.set_yticklabels(names)
for i in range(4):
    for j in range(4): ax.text(j, i, f"{C[i, j]:.2f}", ha="center", va="center", color="w" if abs(C[i, j]) > .6 else "k")
fig.colorbar(im, label="covariance (= correlation, as data are standardized)")
ax.set_title("Which features vary together?")
fig.tight_layout(rect=(0, 0.08, 1, 0.94))
save(fig, "02_covariance", "Step 2: the covariance matrix",
     "Large off-diagonal values (red) mean two features are redundant: petal length, petal width and sepal length are strongly linked. This is the redundancy PCA removes.")

# 3 eigen
vals, vecs = np.linalg.eigh(C)
o = np.argsort(vals)[::-1]; vals, vecs = vals[o], vecs[:, o]
for k in range(4):
    if vecs[np.argmax(np.abs(vecs[:, k])), k] < 0: vecs[:, k] *= -1   # fixed sign convention
ratio = vals / vals.sum()
fig, ax = plt.subplots(1, 2, figsize=(15, 6))
ax[0].bar(range(1, 5), ratio * 100, color="#4c72b0")
for i, r in enumerate(ratio): ax[0].text(i + 1, r * 100 + 1, f"{r*100:.1f}%\n(eigenvalue {vals[i]:.2f})", ha="center", fontsize=10)
ax[0].set_xticks(range(1, 5)); ax[0].set_xticklabels([f"PC{i}" for i in range(1, 5)]); ax[0].set_ylim(0, 85)
ax[0].set_ylabel("share of total variance (%)"); ax[0].set_title("A. Eigenvalues: how much each direction explains")
ax[1].scatter(Z[:, 2], Z[:, 1], c=cc, s=14, alpha=0.6)
for k, c in zip(range(2), ["k", "crimson"]):
    ax[1].annotate("", xy=vecs[[2, 1], k] * 1.6 * np.sqrt(vals[k]), xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=c, lw=3))
    ax[1].text(*(vecs[[2, 1], k] * 1.75 * np.sqrt(vals[k])), f"PC{k+1}", color=c, fontweight="bold")
ax[1].set_xlabel("petal length (standardized)"); ax[1].set_ylabel("sepal width (standardized)")
ax[1].set_title("B. Eigenvectors: directions of most spread\n(shown in two of the four dimensions)")
fig.tight_layout(rect=(0, 0.06, 1, 0.92))
save(fig, "03_eigen", "Step 3: eigenvalues and eigenvectors of the covariance matrix",
     "Each eigenvector is a direction in feature space; its eigenvalue is the variance along it. Sorting by eigenvalue ranks the directions. PC1 alone holds about 73% of the information in this dataset.")

# 4 rotate
P = Z @ vecs
fig, ax = plt.subplots(1, 2, figsize=(15, 6), gridspec_kw={"width_ratios": [1.6, 1]})
ax[0].scatter(P[:, 0], P[:, 1], c=cc, s=16); legend(ax[0])
ax[0].set_xlabel(f"PC1 ({ratio[0]*100:.0f}%)"); ax[0].set_ylabel(f"PC2 ({ratio[1]*100:.0f}%)"); ax[0].set_title("A. The data in the new coordinates")
im = ax[1].imshow(vecs[:, :4].T, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto"); ax[1].grid(False)
ax[1].set_xticks(range(4)); ax[1].set_xticklabels(names, rotation=25); ax[1].set_yticks(range(4)); ax[1].set_yticklabels([f"PC{i}" for i in range(1, 5)])
for i in range(4):
    for j in range(4): ax[1].text(j, i, f"{vecs[j, i]:.2f}", ha="center", va="center", fontsize=10)
ax[1].set_title("B. Loadings: recipe of each PC")
fig.tight_layout(rect=(0, 0.06, 1, 0.92))
save(fig, "04_rotate", "Step 4: multiply the data by the eigenvector matrix - a rotation to the new axes",
     "PC1 is roughly 'overall flower size' (petal and sepal length plus petal width all load the same way). The species separate along PC1 even though PCA never saw the species. In the track project, loadings tell us which sensors drive each PC.")

# 5 keep k
k = 2
cum = np.cumsum(ratio)
fig, ax = plt.subplots(1, 2, figsize=(15, 6))
ax[0].plot(range(1, 5), cum * 100, "o-", lw=2); ax[0].axvline(k, color="crimson", ls="--"); ax[0].set_ylim(0, 105)
ax[0].text(k + 0.05, 40, f"keep k = {k}:\n{cum[k-1]*100:.1f}% of variance", color="crimson")
ax[0].set_xticks(range(1, 5)); ax[0].set_xlabel("number of components kept"); ax[0].set_ylabel("cumulative variance explained (%)"); ax[0].set_title("A. How many components to keep?")
ax[1].scatter(P[:, 0], P[:, 1], c=cc, s=16); legend(ax[1]); ax[1].set_xlabel("PC1"); ax[1].set_ylabel("PC2")
ax[1].set_title(f"B. Result: 4 features reduced to {k}")
fig.tight_layout(rect=(0, 0.06, 1, 0.92))
save(fig, "05_keep_k", f"Step 5: keep the first {k} components, discard the rest",
     f"Two numbers per flower now describe {cum[k-1]*100:.0f}% of the original variation in four. The dropped PCs are mostly noise. For the track sections we kept 15 PCs (about 79% of 207 features) for clustering.")

# cross-check
sk = PCA().fit(Z)
print("max |eigenvalue diff| vs sklearn:", np.abs(sk.explained_variance_ - vals).max())
print("max |loading diff| (abs) vs sklearn:", np.abs(np.abs(sk.components_.T) - np.abs(vecs)).max())
print("explained ratio:", ratio.round(4))
