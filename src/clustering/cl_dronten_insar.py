"""Dronten: clusters/outliers with one pooled InSAR velocity line (all tracks and periods)."""
import re
import numpy as np, pandas as pd, pyogrio
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from src.common.cl_common import *

style()
P = r"P:\11212716-011-et-ms-fusion\2.Dronten_railway_data\Dronten_ET_fusion.gpkg"
G = pyogrio.read_dataframe(P, read_geometry=False).sort_values("chainage_m").reset_index(drop=True)
cl = pd.read_csv(WORK / "clusters_dronten.csv").sort_values("chainage_m").reset_index(drop=True)
assert (cl.section_id.values == G.section_id.values).all()
ch = cl.chainage_m.values
lab = np.where(cl.outlier_both, 0, cl.cluster).astype(int)
groups = [0] + list(range(1, lab.max() + 1))
COL = {**{i + 1: plt.cm.tab10(i) for i in range(lab.max())}, 0: "#222222"}
vel = [c for c in G.columns if c.startswith("insar_") and c.endswith("_velocity_median")]
npt = [c.replace("_velocity_median", "_n_points") for c in vel]
V = G[vel].values.astype(float)
N = G[npt].fillna(0).values if all(c in G for c in npt) else np.isfinite(V).astype(float)
print(len(vel), "sources:", [re.sub(r"insar_|_VV", "", c.replace("_velocity_median", "")) for c in vel])

HALF = 50.0
med = np.full(len(ch), np.nan); q1, q3 = med.copy(), med.copy(); cnt = np.zeros(len(ch))
for i, c in enumerate(ch):
    w = np.abs(ch - c) <= HALF
    v = V[w].ravel(); v = v[np.isfinite(v)]
    cnt[i] = N[w].sum()
    if len(v) >= 5:
        med[i], q1[i], q3[i] = np.median(v), *np.percentile(v, [25, 75])
gm = np.nanmedian(V)

from src.common import cpt_interp as CI
from scipy.stats import spearmanr
fig, ax = plt.subplots(6, 1, figsize=(18, 17), sharex=True, gridspec_kw=dict(height_ratios=[0.5, 2.0, 1.1, 1.1, 1.9, 0.9], hspace=0.5))
for g in groups:
    m = lab == g
    ax[0].vlines(ch[m], 0, 1, color=COL[g], lw=2.5)
ax[0].set_yticks([]); ax[0].grid(False); ax[0].set_xlim(0, ch.max())
ax[0].set_title("A. Section type and outliers", loc="left")
ax[0].legend(handles=[Patch(color=COL[g], label=(f"C{g} (n={(lab == g).sum()})" if g else f"Outlier (n={(lab == 0).sum()})")) for g in groups],
             ncol=len(groups), loc="lower right", bbox_to_anchor=(1, 0.95), frameon=False, fontsize=10)
a = ax[1]
start = 0
for i in range(1, len(lab) + 1):
    if i == len(lab) or lab[i] != lab[start]:
        a.axvspan(ch[start] - 2.5, ch[i - 1] + 2.5, color=COL[lab[start]], alpha=0.13, lw=0)
        start = i
a.fill_between(ch, q1, q3, color="#555", alpha=0.25, label="25-75% of section medians in the window")
a.plot(ch, med, color="k", lw=2, label=f"median velocity, all sources (±{HALF:.0f} m window)")
a.axhline(0, color="k", lw=0.8); a.axhline(gm, color="#d62728", ls="--", lw=1.2, label=f"global median {gm:.2f} mm/yr")
a.set_ylabel("InSAR velocity (mm/yr)"); a.legend(loc="lower right", fontsize=10.5)
a.set_title(f"B. One InSAR velocity line: {len(vel)} sources pooled (clusters shaded)", loc="left")
PS = pd.read_parquet(r"P:\11212716-011-et-ms-fusion\2.Dronten_railway_data\ps_model\points_features.parquet",
                     columns=["chainage_m", "cross_track_m", "mean_velocity", "period"])
for k, per in enumerate(["2019_2023", "2020_2024"]):
    a2 = ax[2 + k]
    s = PS[PS.period == per]
    sc = a2.scatter(s.chainage_m, s.cross_track_m, c=s.mean_velocity, s=14, cmap="RdBu", vmin=-5, vmax=5, lw=0)
    a2.axhline(0, color="k", lw=0.6, ls=":"); a2.set_ylim(-31, 31); a2.set_ylabel("across track (m)")
    a2.set_title(f"C{k + 1}. Satellite points seen along the track, {per.replace('_', '-')} (n={len(s)})", loc="left", fontsize=11)
A = CI.combined("dronten", ax[4], ax[5], ch.max(), ch, lab, med)
ax[4].set_title("D. Soil type from CPTs (Ic, Robertson 1990) and borehole descriptions (BRO + DINO), within 200-300 m of the track", loc="left", pad=14)
ax[5].set_title("E. Thickness of clay + peat in the top 10 m", loc="left")
ax[5].set_xlabel("chainage (m)")
p0, p1 = ax[2].get_position(), ax[3].get_position()
cax = fig.add_axes([0.915, p1.y0, 0.01, p0.y1 - p1.y0])
cb = fig.colorbar(sc, cax=cax); cb.set_label("PS velocity along line of sight (mm/yr)\nred = away from satellite")
savefig(fig, "dronten", "16_clusters_and_global_insar_trend",
        title="Dronten: section types along the track and one pooled InSAR velocity",
        caption="Top: section types. B: pooled velocity line (clusters shaded). C: every individual satellite point (PS) at its true position along (x) and across (y) the track, coloured by line-of-sight velocity. D-E: BRO CPTs (Ic from qc and friction ratio, water table 1 m, 18 kN/m3) and boreholes (BRO BHR-GT/P/G plus DINO) coded sand / silty sand / silt / clay / peat; bars are 15 m wide at the position of each CPT (triangle) or borehole (diamond), gaps = no data. InSAR was never used to build the clusters.")
S = pd.DataFrame({"lab": lab, "med": med}).dropna()
print(S.groupby("lab").med.agg(["count", "median"]).round(2).to_string())
