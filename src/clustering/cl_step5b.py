"""Figure 11: distribution of section-level InSAR values per cluster (violin + box), one panel per source."""
import re
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from src.common.cl_common import *

style()
cl = pd.read_csv(WORK / "clusters_deventer.csv")
ins = pd.read_csv(WORK / "insar_cols_deventer.csv")
stems = sorted({re.sub(r"_(n_points|n_velocity_valid|median_distance_m|velocity_\w+)$", "", c) for c in ins.columns if c.startswith("insar_")})
lab = np.where(cl.outlier_both, 0, cl.cluster).astype(int)
K = lab.max()
_, COL = cluster_palette(K)
groups = list(range(1, K + 1)) + [0]
tick = [f"C{g}" for g in range(1, K + 1)] + ["Out"]


def short(s):
    m = re.match(r"insar_(\d+)_(\d+)_(IW\d)_VV_(\d{4})_(\d{4})", s)
    return f"track {m[1]}/{m[2]}, {m[4]}-{m[5]}"


fig, axs = plt.subplots(2, 4, figsize=(20, 9), sharey=True)
for a, s in zip(axs.ravel(), stems):
    v = ins[f"{s}_velocity_median"].values
    data = [v[(lab == g) & np.isfinite(v)] for g in groups]
    pos = np.arange(len(groups))
    ok = [len(d) > 2 for d in data]
    vp = a.violinplot([d if o else [0] for d, o in zip(data, ok)], positions=pos, showextrema=False, widths=0.9)
    for b, g, o in zip(vp["bodies"], groups, ok):
        b.set_facecolor(COL[g]); b.set_alpha(0.35 if o else 0); b.set_edgecolor("none")
    a.boxplot([d for d in data], positions=pos, widths=0.22, showfliers=False, patch_artist=True,
              boxprops=dict(facecolor="white"), medianprops=dict(color="k", lw=2))
    a.axhline(0, color="grey", lw=0.8, ls="--")
    a.set_xticks(pos); a.set_xticklabels([f"{t}\nn={len(d)}" for t, d in zip(tick, data)], fontsize=9)
    a.set_title(short(s), fontsize=11)
axs[0, 0].set_ylabel("InSAR velocity (mm/yr)"); axs[1, 0].set_ylabel("InSAR velocity (mm/yr)")
axs[0, 0].set_ylim(*np.nanpercentile(ins[[f"{s}_velocity_median" for s in stems]].values, [0.5, 99.5]))
fig.tight_layout(rect=(0, 0.06, 1, 0.94))
savefig(fig, "deventer", "11_insar_by_cluster", "InSAR velocity per section type: the distributions overlap almost completely",
        "Each section's median InSAR velocity, grouped by cluster (n = sections with InSAR points). Violin = distribution, box = quartiles, line = median, dashed = 0 mm/yr. "
        "n differs per cluster because not every section has InSAR points nearby. Overlapping boxes mean the cluster does not separate the ground motion.")
