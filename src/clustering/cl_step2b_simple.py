"""Figure 03b: preprocessing with plain standardisation (subtract mean, divide by standard deviation)."""
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from src.common.cl_common import *

style()
F = pd.read_csv(WORK / "cl_features_deventer.csv")
X = F.drop(columns=["section_id", "chainage_m"])
ch = F.chainage_m.values
nan_mask = X.isna()
Xraw = X.fillna(X.median())
Xi = smooth_features(Xraw)
Z = (Xi - Xi.mean()) / Xi.std(ddof=0)

pick = []
for pat in ("ahn6_rough_core", "mls_zrel_outer", "heli2026_roughness_m_r050cm_median", "env_glg_center"):
    c = [x for x in X if x == pat] or [x for x in X if pat.split("_")[0] in x][:1]
    pick.append(c[0])

fig, ax = plt.subplots(len(pick), 3, figsize=(20, 3.6 * len(pick)), gridspec_kw={"width_ratios": [1.6, 1.6, 1]})
for i, c in enumerate(pick):
    col = GROUP_COL[sensor_of(c)]
    mu, sd = Xi[c].mean(), Xi[c].std(ddof=0)
    a = ax[i, 0]
    if SMOOTH_W:
        a.plot(ch, Xraw[c], color="#aaaaaa", lw=0.6, label="raw feature")
        a.plot(ch, Xi[c], color=col, lw=1.4, label=f"moving mean ({SMOOTH_W} sections = {SMOOTH_W*5} m)")
    else:
        a.plot(ch, Xi[c], color=col, lw=0.8, label="feature (gaps filled with median)")
    a.axhline(mu, color="k", lw=1.6, label="mean")
    a.axhspan(mu - sd, mu + sd, color="k", alpha=0.12, label="mean ± 1 std")
    gap = nan_mask[c].values
    if gap.any():
        a.fill_between(ch, *a.get_ylim(), where=gap, color="red", alpha=0.15, label="missing -> imputed")
    a.set_ylabel(c, fontsize=11); a.legend(fontsize=10, loc="upper right")
    a = ax[i, 1]
    a.plot(ch, Z[c], color=col, lw=0.8)
    a.axhline(0, color="k", lw=0.8); a.axhspan(-1, 1, color="k", alpha=0.12)
    a.set_ylabel("z-score = (x - mean) / std", fontsize=11)
    a = ax[i, 2]
    a.hist(Z[c], bins=40, color=col, alpha=0.85)
    a.axvline(0, color="k", lw=1.5); a.axvspan(-1, 1, color="k", alpha=0.12)
    a.set_xlabel("z-score", fontsize=13)
    a.text(0.97, 0.9, f"max |z| = {Z[c].abs().max():.1f}", transform=a.transAxes, ha="right", fontsize=12)
for a in ax.ravel():
    a.tick_params(labelsize=12)
ax[0, 0].set_title("A. Raw feature, its mean and ± 1 std", fontsize=15)
ax[0, 1].set_title("B. After standardising: mean 0, std 1", fontsize=15)
ax[0, 2].set_title("C. Distribution of the z-scores", fontsize=15)
ax[-1, 0].set_xlabel("chainage (m)", fontsize=13); ax[-1, 1].set_xlabel("chainage (m)", fontsize=13)
fig.tight_layout(rect=(0, 0.04, 1, 0.95))
savefig(fig, "deventer", "03_preprocessing",
        title="Step 2a - Preprocessing: fill gaps, " + (f"smooth ({SMOOTH_W * 5} m moving mean), " if SMOOTH_W else "") + "subtract the mean, divide by the standard deviation",
        caption=("Sensor features are first smoothed with a centred moving mean (environment features are not), then standardised: z = (x - mean) / std, no detrending, no clipping. "
                 "Smoothing damps single-section spikes such as masts. " if SMOOTH_W else
                 "Plain standardisation: z = (x - mean) / std, no detrending, no clipping. Shape of the curve is unchanged; only the axis changes. Outliers such as masts stay large and inflate the std, "
                 "which squeezes the normal sections. ") + "Each sensor then gets equal total weight; Environment 10%.")
