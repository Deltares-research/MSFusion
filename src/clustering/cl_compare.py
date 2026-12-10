"""Figure 11: Deventer vs Dronten side by side."""
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from sklearn.decomposition import PCA
from src.common.cl_common import *

style()
dv = pd.read_csv(WORK / "clusters_deventer.csv"); dr = pd.read_csv(WORK / "clusters_dronten.csv")
S = pd.read_csv(WORK / "cl_scaled_raw_deventer.csv").drop(columns="section_id")
cum_dv = np.cumsum(PCA().fit(S).explained_variance_ratio_); cum_dr = np.load(WORK / "dronten_cum_var.npy")
vd = pd.read_csv(WORK / "cl_validation_insar_deventer.csv"); vr = pd.read_csv(WORK / "cl_validation_insar_dronten.csv")
pal = plt.cm.tab10


def lab(d):
    return np.where(d.outlier_both, 0, d.cluster).astype(int)


def strip(a, d, title):
    L = lab(d); ch = d.chainage_m.values
    for g in sorted(set(L)):
        a.vlines(ch[L == g], 0, 1, color="#222" if g == 0 else pal(g - 1), lw=2.5)
    a.set_yticks([]); a.set_xlim(0, 6600); a.set_title(title); a.set_xlabel("chainage (m)")
    a.legend(handles=[Patch(color="#222" if g == 0 else pal(g - 1), label=(f"C{g} (n={(L==g).sum()})" if g else f"outliers (n={(L==0).sum()})")) for g in sorted(set(L), key=lambda x: (x == 0, x))],
             ncol=6, loc="upper center", bbox_to_anchor=(0.5, -0.45), fontsize=9)


fig = plt.figure(figsize=(19, 11)); gs = fig.add_gridspec(3, 2, height_ratios=[0.6, 0.6, 2.2], hspace=0.95, wspace=0.25)
strip(fig.add_subplot(gs[0, :]), dv, "A. Deventer: 6.6 km, 1,314 sections")
strip(fig.add_subplot(gs[1, :]), dr, "B. Dronten: 2.9 km, 574 sections (same x-scale)")
a = fig.add_subplot(gs[2, 0])
a.plot(range(1, 41), cum_dv[:40] * 100, "o-", ms=4, label="Deventer (207 features)"); a.plot(range(1, 41), cum_dr[:40] * 100, "s-", ms=4, label="Dronten (73 features)")
a.axhline(90, color="grey", ls="--", lw=1); a.set_xlabel("number of principal components"); a.set_ylabel("cumulative variance explained (%)")
a.set_title("C. Dronten is simpler: 15 PCs vs 38 reach 90%"); a.legend()
a = fig.add_subplot(gs[2, 1])
for off, v, c, n in [(0, vd, "#1f77b4", "Deventer"), (len(vd) + 1, vr, "#ff7f0e", "Dronten")]:
    x = np.arange(len(v)) + off
    a.bar(x, v.null95, color="#ccc", label="95% of shifted-cluster null" if off == 0 else None); a.scatter(x, v.eta2, color=c, s=60, zorder=3, label=f"{n}: observed")
a.set_xticks([]); a.set_ylabel("InSAR velocity variance explained by cluster (eta$^2$)")
a.set_title("D. InSAR vs clusters: nothing at Deventer, a weak link at Dronten"); a.legend(fontsize=9)
fig.tight_layout(rect=(0, 0.05, 1, 0.94))
savefig(fig, "dronten", "11_comparison_deventer_dronten", "Deventer vs Dronten: same workflow, different sites",
        "Cluster colours are not matched between sites (C1 is just the largest cluster). Panel D: bars = 95th percentile of a null where cluster labels are shifted along the track; dots = observed, 8 InSAR sources per site (4 tracks x 2 periods). "
        "Dronten has fewer sensors (AHN4, AHN5, MLS; no heli, no AHN6).")
