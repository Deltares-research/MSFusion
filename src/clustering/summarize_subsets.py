"""Compare the feature-subset runs: k, outliers, contiguity, agreement with the full run, and what the clusters relate to (GLG, soil, InSAR)."""
import sys
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import adjusted_rand_score
from src.common.cl_common import *
from src.clustering.run_subsets import SUBSETS

style()
smooth = "--smooth" in sys.argv
base = HERE / ("work_sub_smoothed" if smooth else "work_sub")
figroot = HERE / ("clustering_figures_subsets_smoothed" if smooth else "clustering_figures_subsets")
ref = pd.read_csv(base / "ALL_reference" / "clusters_deventer.csv")
lref = np.where(ref.outlier_both, 0, ref.cluster)
rows = []
for tag in SUBSETS:
    d = base / tag
    if not (d / "cl_validation_env_deventer.csv").exists():
        continue
    cl = pd.read_csv(d / "clusters_deventer.csv")
    lab = np.where(cl.outlier_both, 0, cl.cluster)
    ok = (lab > 0) & (lref > 0)
    ve = pd.read_csv(d / "cl_validation_env_deventer.csv").set_index("variable")
    vi = pd.read_csv(d / "cl_validation_insar_deventer.csv")
    rng = np.random.default_rng(0)
    shuf = np.mean([(np.roll(lab, s)[1:] == lab[1:]).mean() for s in rng.integers(50, len(lab) - 50, 100)])
    pca = pd.read_csv(d / "cl_pca_scores_raw_deventer.csv")
    sc = pd.read_csv(d / "cl_scaled_raw_deventer.csv").drop(columns="section_id")
    ev = np.sort(np.linalg.eigvalsh(np.cov(sc.values.T)))[::-1]
    rows.append(dict(subset=tag, n_features=sc.shape[1], pcs_for_90pct=int(np.searchsorted(np.cumsum(ev) / ev.sum(), 0.9) + 1),
                     k=int(lab.max()), outliers=int((lab == 0).sum()), neighbour_same=(lab[1:] == lab[:-1]).mean(), neighbour_same_null=shuf,
                     ARI_vs_ALL=adjusted_rand_score(lref[ok], lab[ok]),
                     glg_eta2=ve.eta2.iloc[0], glg_null95=ve.null95.iloc[0], soil_eta2=ve.eta2.iloc[1], soil_null95=ve.null95.iloc[1],
                     insar_above_null=int((vi.eta2 > vi.null95).sum()), insar_sources=len(vi), insar_eta2_mean=vi.eta2.mean(), insar_null95_mean=vi.null95.mean()))
R = pd.DataFrame(rows)
R.to_csv(base / "subset_comparison.csv", index=False)
print(R.round(3).to_string(index=False))

fig, ax = plt.subplots(2, 3, figsize=(20, 10.5))
x = np.arange(len(R)); lbl = R.subset.str.replace("_", "\n").str.replace("+ENV", "\n+ENV", regex=False)
cols = ["#999999" if s == "ALL_reference" else "#1f77b4" for s in R.subset]
a = ax[0, 0]; a.bar(x, R.k, color=cols); a.set_title("A. Number of clusters chosen"); a.set_ylabel("k (most reproducible, 3-6)")
for i, (k, o) in enumerate(zip(R.k, R.outliers)): a.text(i, k + 0.1, f"{o} outl.", ha="center", fontsize=9)
a = ax[0, 1]; a.bar(x, R.ARI_vs_ALL, color=cols); a.set_title("B. Same grouping as the full run?"); a.set_ylabel("adjusted Rand index vs all sources (non-outliers)"); a.set_ylim(0, 1)
a = ax[0, 2]; a.bar(x - 0.2, R.neighbour_same, 0.4, color=cols, label="observed"); a.bar(x + 0.2, R.neighbour_same_null, 0.4, color="#cccccc", label="shifted-label null")
a.set_title("C. Do clusters form continuous stretches?"); a.set_ylabel("neighbouring 5 m sections in the same cluster"); a.legend(fontsize=9); a.set_ylim(0, 1)
a = ax[1, 0]; a.bar(x - 0.2, R.glg_eta2, 0.4, color=cols); a.bar(x + 0.2, R.glg_null95, 0.4, color="#cccccc", label="95% null")
a.set_title("D. Groundwater (GLG) explained by clusters"); a.set_ylabel("eta squared"); a.legend(fontsize=9)
a = ax[1, 1]; a.bar(x - 0.2, R.soil_eta2, 0.4, color=cols); a.bar(x + 0.2, R.soil_null95, 0.4, color="#cccccc", label="95% null")
a.set_title("E. Soil class explained by clusters"); a.set_ylabel("eta squared"); a.legend(fontsize=9)
a = ax[1, 2]; a.bar(x - 0.2, R.insar_eta2_mean, 0.4, color=cols); a.bar(x + 0.2, R.insar_null95_mean, 0.4, color="#cccccc", label="mean 95% null")
for i, (n, m) in enumerate(zip(R.insar_above_null, R.insar_sources)): a.text(i - 0.2, R.insar_eta2_mean.iloc[i], f"{n}/{m}", ha="center", va="bottom", fontsize=9)
a.set_title("F. InSAR velocity explained by clusters"); a.set_ylabel("mean eta squared over 8 sources (labels: sources above null)"); a.legend(fontsize=9)
for a in ax.ravel():
    a.set_xticks(x); a.set_xticklabels(lbl, fontsize=9)
fig.tight_layout(rect=(0, 0.05, 1, 0.94))
d = figroot / "summary"; d.mkdir(parents=True, exist_ok=True)
fig.suptitle("Which sensor sources are needed? PCA + clustering re-run on subsets of the inputs (always with environment)", fontsize=16, fontweight="bold", x=0.01, ha="left")
fig.text(0.01, 0.01, "Grey = full run (AHN4+AHN6+MLS+Heli+ENV). Same pipeline in every run (mean/std scaling, equal weight per source, environment 10%, k-means on the first 15 PCs, k in 3-6). "
         "Null = cluster pattern circularly shifted along the track.", fontsize=10.5, color="#444")
fig.savefig(d / "subset_comparison.png", dpi=200, bbox_inches="tight", facecolor="white")
print("saved", d / "subset_comparison.png")
