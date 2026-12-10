"""Figure 15: clusters and outliers along the chainage with the median InSAR velocity (slope) of every track and period."""
import re
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from src.common.cl_common import *

style()
cl = pd.read_csv(WORK / "clusters_deventer.csv")
ins = pd.read_csv(WORK / "insar_cols_deventer.csv")
assert (cl.section_id.values == ins.section_id.values).all()
ch = cl.chainage_m.values
lab = np.where(cl.outlier_both, 0, cl.cluster).astype(int)
COL = {1: "#1f77b4", 2: "#ff7f0e", 3: "#2ca02c", 4: "#d62728", 0: "#222222"}
NAMES = {1: "C1 Standard at-grade track", 2: "C2 Raised track, deep groundwater", 3: "C3 Slope structures / vegetation",
         4: "C4 High embankment crest", 0: "Outlier"}
stems = sorted({re.sub(r"_(n_points|n_velocity_valid|median_distance_m|velocity_\w+)$", "", c) for c in ins.columns if c.startswith("insar_")})
tracks = sorted({re.match(r"insar_(\d+_\d+_IW\d)", s)[1] for s in stems})
PCOL = {"2019_2023": "#1f77b4", "2020_2024": "#ff7f0e"}


def shade(a):
    start = 0
    for i in range(1, len(lab) + 1):
        if i == len(lab) or lab[i] != lab[start]:
            if lab[start] != 1:   # the standard cluster stays white so the others stand out
                a.axvspan(ch[start] - 2.5, ch[i - 1] + 2.5, color=COL[lab[start]], alpha=0.12, lw=0)
            start = i


fig = plt.figure(figsize=(18, 14))
gs = fig.add_gridspec(6, 1, height_ratios=[0.55, 1, 1, 1, 1, 1], hspace=0.55)
a0 = fig.add_subplot(gs[0])
for g in COL:
    m = lab == g
    a0.vlines(ch[m], 0, 1, color=COL[g], lw=1.6)
a0.set_yticks([]); a0.set_xlim(0, ch.max()); a0.grid(False)
a0.set_title("A. Section type (k-means clusters) and outliers", loc="left")
a0.legend(handles=[Patch(color=c, label=NAMES[g]) for g, c in COL.items()], ncol=3, loc="lower right", bbox_to_anchor=(1, 0.95), frameon=False, fontsize=10)

allv = []
axs = []
for k, t in enumerate(tracks):
    a = fig.add_subplot(gs[k + 1], sharex=a0)
    axs.append(a)
    shade(a)
    for s in stems:
        if not s.startswith(f"insar_{t}"):
            continue
        per = re.search(r"(\d{4}_\d{4})$", s)[1]
        v = ins[f"{s}_velocity_median"].values
        allv.append(v)
        ok = np.isfinite(v)
        a.plot(ch[ok], v[ok], ".", ms=4, color=PCOL[per], alpha=0.55, label=f"{per.replace('_', '-')}")
        sm = pd.Series(v).rolling(21, center=True, min_periods=5).median().values   # 105 m running median to show the trend
        a.plot(ch, sm, color=PCOL[per], lw=1.8)
    a.axhline(0, color="k", lw=0.8)
    a.set_ylabel("velocity\n(mm/yr)")
    a.set_title(f"{'BCDE'[k]}. InSAR track {t.replace('_', '/')}: median velocity per 5 m section", loc="left")
    a.legend(ncol=2, loc="upper right", fontsize=10, markerscale=2)
A = np.vstack(allv)
lim = np.nanpercentile(np.abs(A), 99)
for a in axs:
    a.set_ylim(-lim, lim)
a = fig.add_subplot(gs[5], sharex=a0)
shade(a)
med = np.nanmedian(A, axis=0)
a.plot(ch, med, ".", ms=4, color="#555", alpha=0.6)
a.plot(ch, pd.Series(med).rolling(21, center=True, min_periods=5).median().values, color="k", lw=2)
a.axhline(0, color="k", lw=0.8); a.set_ylim(-lim, lim)
a.set_ylabel("velocity\n(mm/yr)"); a.set_xlabel("chainage (m)")
a.set_title("F. Median over all 8 InSAR sources (line = 105 m running median)", loc="left")
savefig(fig, "deventer", "15_clusters_and_insar_along_chainage",
        title="Section types along the track and the InSAR velocity (slope) of every track and period",
        caption="Shading in B-F = cluster of the section (white = C1, grey-black = outlier). Dots = median InSAR vertical-equivalent velocity of the PS points in a 5 m section (gaps = no PS). "
                "InSAR was never used to build the clusters.")
