"""Step 1: build + clean the Deventer section feature table; figures 01 (inputs) and 02 (cleaning)."""
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from src.common.cl_common import *

style()
ids, raw = load_deventer_raw()
ch = ids.chainage_m.values
clean, log = clean_features(raw)
out = pd.concat([ids, clean], axis=1)
out.to_csv(WORK / "cl_features_deventer.csv", index=False)
pd.DataFrame(log, columns=["step", "n_columns"]).to_csv(WORK / "cl_features_log_deventer.csv", index=False)
print(pd.DataFrame(log).to_string())
grp_raw = pd.Series([sensor_of(c) for c in raw]).value_counts()
grp_clean = pd.Series([sensor_of(c) for c in clean]).value_counts()
print(grp_raw.to_dict(), grp_clean.to_dict())

# ---------------- Figure 01: what goes in ----------------
fig = plt.figure(figsize=(18, 11))
gs = fig.add_gridspec(3, 2, height_ratios=[1.0, 1.05, 1.05], width_ratios=[1, 1.35], hspace=0.45, wspace=0.18)

ax = fig.add_subplot(gs[0, 0])
cats = [s for s in SENSOR_ORDER if s in grp_raw.index]
ax.barh(cats[::-1], [grp_raw[c] for c in cats[::-1]], color=[GROUP_COL[c] for c in cats[::-1]])
for i, c in enumerate(cats[::-1]):
    ax.text(grp_raw[c] + 2, i, str(grp_raw[c]), va="center")
ax.set_xlabel("number of candidate columns"); ax.set_title("A. Candidate features per source"); ax.grid(False)

ax = fig.add_subplot(gs[0, 1]); ax.axis("off")
desc = [("AHN4", "Airborne laser, older epoch: height spread, roughness, planarity, density, crest shape"),
        ("AHN6", "Airborne laser, newer epoch: same descriptors"),
        ("MLS", "Mobile laser scanning from a train: very dense, sees the track bed and slopes"),
        ("Heli", "Helicopter laser 2020/2024/2026: same descriptors + vegetation-masked height change"),
        ("Environment", "Groundwater level (GLG) and dominant soil class (GeoTOP, 5 m and 12 m depth)")]
for i, (k, t) in enumerate(desc):
    y = 0.88 - i * 0.19
    ax.add_patch(FancyBboxPatch((0, y - 0.07), 0.16, 0.14, boxstyle="round,pad=0.01", fc=GROUP_COL[k], ec="none", transform=ax.transAxes))
    ax.text(0.08, y, k, color="white", ha="center", va="center", fontweight="bold", transform=ax.transAxes)
    ax.text(0.19, y, t, va="center", transform=ax.transAxes, fontsize=12)
ax.set_title("B. What each source measures", loc="left")

ax = fig.add_subplot(gs[1, :])
X = pd.read_csv(WORK / "sections_features.csv")
H = pd.read_csv(WORK / "heli_features.csv")
M = []
for c in ("ahn4_n_points", "ahn6_n_points", "mls_n_points"):
    v = X[c].values.astype(float); M.append(np.clip(v / np.nanpercentile(v, 95), 0, 1))
M.append(H["heli2026_roughness_m_r050cm_median"].notna().values.astype(float))
M.append(X.env_glg_center.notna().values.astype(float))
labels = ["AHN4 points", "AHN6 points", "MLS points", "Heli (2026) present", "GLG present"]
ax.imshow(np.array(M), aspect="auto", cmap="viridis", interpolation="nearest", extent=[ch.min(), ch.max(), len(M), 0], vmin=0, vmax=1)
ax.set_yticks(np.arange(len(M)) + 0.5); ax.set_yticklabels(labels); ax.grid(False)
ax.set_xlabel("chainage along the track (m)")
ax.annotate("no heli 2026 here", (300, 3.5), color="white", ha="center", fontsize=10, fontweight="bold")
ax.annotate("no GLG", (1100, 4.5), color="white", ha="center", fontsize=9, fontweight="bold")
ax.set_title("C. Data coverage along the track (point density relative to the 95th percentile)")

ax = fig.add_subplot(gs[2, :])
ax.plot(ch, X.ahn6_z_median, color=GROUP_COL["AHN6"], label="AHN6 median height (m)")
ax.set_xlabel("chainage along the track (m)"); ax.set_ylabel("height (m)")
ax2 = ax.twinx(); ax2.plot(ch, X.env_glg_center, color=GROUP_COL["Environment"], label="GLG (groundwater)")
ax2.set_ylabel("lowest groundwater level"); ax2.grid(False); ax2.spines["right"].set_visible(True)
h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels(); ax.legend(h1 + h2, l1 + l2, loc="upper right")
ax.set_title("D. The track itself: height profile and groundwater along the 6.6 km line")
savefig(fig, "deventer", "01_input_data",
        title=f"Step 1 - Input data: {len(ids)} track sections described by {raw.shape[1]} non-InSAR measurements",
        caption="Each 5 m section is summarised by laser-scanning shape descriptors from 4 sources (AHN4, AHN6, MLS, Heli) plus groundwater/soil. InSAR is deliberately excluded and only used later to check the clusters.")

# ---------------- Figure 02: cleaning ----------------
fig = plt.figure(figsize=(18, 10.5))
gs = fig.add_gridspec(2, 2, height_ratios=[1, 1], width_ratios=[1.1, 1], hspace=0.45, wspace=0.25)
ax = fig.add_subplot(gs[:, 0])
names = [l[0] for l in log]; nums = [l[1] for l in log]
y = np.arange(len(log))[::-1]
ax.barh(y, nums, color="#4c72b0")
for yi, n, i in zip(y, nums, range(len(nums))):
    lab = str(n) if i == 0 else f"{n}  (-{nums[i-1]-n})"
    ax.text(n + 3, yi, lab, va="center", fontsize=11)
ax.set_yticks(y); ax.set_yticklabels(["raw columns"] + ["after: " + n for n in names[1:]]); ax.set_xlim(0, max(nums) * 1.18)
ax.set_xlabel("number of columns left"); ax.set_title("A. Cleaning funnel: from raw columns to model features"); ax.grid(False)

ax = fig.add_subplot(gs[0, 1])
cats = [s for s in SENSOR_ORDER if s in grp_raw.index]
xx = np.arange(len(cats))
ax.bar(xx - 0.2, [grp_raw.get(c, 0) for c in cats], 0.4, color="#bbbbbb", label="before")
ax.bar(xx + 0.2, [grp_clean.get(c, 0) for c in cats], 0.4, color=[GROUP_COL[c] for c in cats], label="after")
for i, c in enumerate(cats):
    ax.text(i + 0.2, grp_clean.get(c, 0) + 2, str(grp_clean.get(c, 0)), ha="center")
ax.set_xticks(xx); ax.set_xticklabels(cats); ax.set_ylabel("columns"); ax.legend(); ax.set_title("B. Columns kept per source")

ax = fig.add_subplot(gs[1, 1])
sel = (ch > 2500) & (ch < 3500)
std = X["mls_z_std"].values; span = (X.mls_z_p90 - X.mls_z_p10).values
ax.plot(ch[sel], span[sel], color="orange", lw=1, label="p90 - p10 height span (dropped)")
ax.plot(ch[sel], std[sel], color="crimson", lw=1, label="z_std (dropped)")
ax.plot(ch[sel], X["mls_zrel_mid"].values[sel], color="navy", lw=1.2, label="binned height relative to crest, mid zone (kept)")
ax.set_xlabel("chainage (m), flat embankment-free stretch"); ax.set_ylabel("MLS height measure (m)"); ax.legend(loc="upper right", fontsize=9)
ax.set_title("C. Why raw spread columns are dropped: masts/vegetation spike them")
savefig(fig, "deventer", "02_feature_cleaning",
        title=f"Step 1 - Cleaning: {raw.shape[1]} raw columns reduced to {clean.shape[1]} informative features",
        caption="Removed: point counts, soil codes (re-added as 0/1 flags), absolute heights (embankment elevation / datum), raw height std (masts, vegetation), near-constant and near-duplicate columns (|rho|>0.95 within a source).")
print("final", clean.shape)
