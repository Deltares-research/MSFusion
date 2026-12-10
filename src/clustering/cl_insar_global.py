"""Figure 16: clusters/outliers with ONE InSAR trend line pooled over all tracks and both periods."""
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from src.common.cl_common import *

style()
cl = pd.read_csv(WORK / "clusters_deventer.csv")
ch = cl.chainage_m.values
lab = np.where(cl.outlier_both, 0, cl.cluster).astype(int)
K = lab.max()
_, COL = cluster_palette(K)
COL = {g: COL[g] for g in list(range(1, K + 1)) + [0]}
if K == 4:
    NAMES = {1: "C1 Standard at-grade track", 2: "C2 Raised track, deep groundwater", 3: "C3 Slope structures / vegetation",
             4: "C4 High embankment crest", 0: "Outlier"}
else:
    NAMES = {**{g: f"C{g} (n={(lab == g).sum()})" for g in range(1, K + 1)}, 0: f"Outlier (n={(lab == 0).sum()})"}
P = pd.read_parquet(r"P:\11212716-011-et-ms-fusion\1.Deventer_railway_data\ps_model\points_clean.parquet")
P = P[(P.absdist <= 15)]   # PS on or next to the track (all sources, both periods)
ps_ch, ps_v = P.chainage.values, P.trend_raw.values   # vertical-equivalent trend over each record, mm/yr

HALF = 50.0   # m, pooling half-window
med = np.full(len(ch), np.nan); q1 = med.copy(); q3 = med.copy(); n = np.zeros(len(ch), int)
for i, c in enumerate(ch):
    v = ps_v[np.abs(ps_ch - c) <= HALF]
    n[i] = len(v)
    if len(v) >= 5:
        med[i], q1[i], q3[i] = np.median(v), *np.percentile(v, [25, 75])

from src.common import cpt_interp as CI
from scipy.stats import spearmanr
fig, ax = plt.subplots(6, 1, figsize=(18, 17), sharex=True, gridspec_kw=dict(height_ratios=[0.5, 2.0, 1.1, 1.1, 1.9, 0.9], hspace=0.5))
for g in COL:
    m = lab == g
    ax[0].vlines(ch[m], 0, 1, color=COL[g], lw=1.6)
ax[0].set_yticks([]); ax[0].grid(False); ax[0].set_xlim(0, ch.max())
ax[0].set_title("A. Section type and outliers", loc="left")
ax[0].legend(handles=[Patch(color=c, label=NAMES[g]) for g, c in COL.items()], ncol=3, loc="lower right", bbox_to_anchor=(1, 0.95), frameon=False, fontsize=10)

a = ax[1]
start = 0
for i in range(1, len(lab) + 1):
    if i == len(lab) or lab[i] != lab[start]:
        if lab[start] != 1:
            a.axvspan(ch[start] - 2.5, ch[i - 1] + 2.5, color=COL[lab[start]], alpha=0.13, lw=0)
        start = i
a.fill_between(ch, q1, q3, color="#555", alpha=0.25, label="25-75% of PS in the window")
a.plot(ch, med, color="k", lw=2, label=f"median trend, all tracks and periods (±{HALF:.0f} m window)")
a.axhline(0, color="k", lw=0.8)
gm = np.nanmedian(ps_v)
a.axhline(gm, color="#d62728", ls="--", lw=1.2, label=f"global median {gm:.2f} mm/yr")
a.set_ylabel("vertical trend (mm/yr)"); a.legend(loc="lower right", fontsize=10.5, ncol=1)
a.set_title("B. One InSAR trend line: all 8 sources and ~6,600 PS pooled", loc="left")
a.set_ylim(np.nanpercentile(q1, 1) - 0.5, np.nanpercentile(q3, 99) + 0.5)

PS = pd.read_parquet(r"P:\11212716-011-et-ms-fusion\1.Deventer_railway_data\ps_model\points_clean.parquet",
                     columns=["chainage", "cross", "trend_raw", "period"])
for k, per in enumerate(sorted(PS.period.unique())):
    a2 = ax[2 + k]
    s = PS[PS.period == per]
    sc = a2.scatter(s.chainage, s.cross, c=s.trend_raw, s=12, cmap="RdBu", vmin=-5, vmax=5, lw=0)
    a2.axhline(0, color="k", lw=0.6, ls=":"); a2.set_ylim(-31, 31); a2.set_ylabel("across track (m)")
    a2.set_title(f"C{k + 1}. Satellite points seen along the track, {str(per).replace('_', '-')} (n={len(s)})", loc="left", fontsize=11)
A = CI.combined("deventer", ax[4], ax[5], ch.max(), ch, lab, med)
ax[4].set_title("D. Soil type from CPTs (Ic, Robertson 1990) and borehole descriptions (BRO + DINO), within 200-300 m of the track", loc="left", pad=14)
ax[5].set_title("E. Thickness of clay + peat in the top 10 m", loc="left")
ax[5].set_xlabel("chainage (m)")
for a_ in (ax[4], ax[5]):
    start = 0
    for i in range(1, len(lab) + 1):
        if i == len(lab) or lab[i] != lab[start]:
            if lab[start] != 1 and a_ is ax[5]:
                a_.axvspan(ch[start] - 2.5, ch[i - 1] + 2.5, color=COL[lab[start]], alpha=0.13, lw=0)
            start = i
p0, p1 = ax[2].get_position(), ax[3].get_position()
cax = fig.add_axes([0.915, p1.y0, 0.01, p0.y1 - p1.y0])
cb = fig.colorbar(sc, cax=cax); cb.set_label("PS vertical-equivalent trend (mm/yr)\nred = moving down")
savefig(fig, "deventer", "16_clusters_and_global_insar_trend",
        title="Section types along the track and one pooled InSAR trend",
        caption="B: PS within 15 m of the track from all 4 tracks and both periods, pooled (fitted vertical-equivalent trend, no common-mode removal); shading = cluster (white = C1). "
                "C: every PS at its true position along/across the track, coloured by trend. D-E: BRO CPTs (Ic from qc and friction ratio, water table 1 m, 18 kN/m3) and boreholes (BRO BHR-GT/P/G plus DINO) coded sand / silty sand / silt / clay / peat; bars are 15 m wide at the position of each CPT (triangle) or borehole (diamond), gaps = no data. InSAR was never used to build the clusters.")

# trend per cluster for the report
S = pd.DataFrame({"lab": lab, "med": med}).dropna()
print(S.groupby("lab").med.agg(["count", "median"]).round(2).to_string())
print("global median", round(gm, 2))
