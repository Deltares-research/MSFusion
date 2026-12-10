"""Step 4: interpret the clusters; figures 07 (profiles), 08 (track view) and 09 (contiguity)."""
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import Patch
import pyogrio
from src.common.cl_common import *

style()
GPKG = r"P:\11212716-011-et-ms-fusion\1.Deventer_railway_data\Deventer_ET_fusion.gpkg"
cl = pd.read_csv(WORK / "clusters_deventer.csv")
F = pd.read_csv(WORK / "cl_features_deventer.csv")
S = pd.read_csv(WORK / "sections_features.csv")
ch = cl.chainage_m.values
lab = np.where(cl.outlier_both, 0, cl.cluster).astype(int)       # 0 = outlier
K = lab.max()
groups = [g for g in range(1, K + 1) if (lab == g).any()] + [0]

NAMES, COL = cluster_palette(K)

X = F.drop(columns=[c for c in ("section_id", "chainage_m") if c in F])
X = smooth_features(X.fillna(X.median()))
Zf = ((X - X.mean()) / X.std(ddof=0).replace(0, np.nan)).fillna(0)
M = Zf.groupby(lab).mean().T                                        # feature x cluster mean z-score

# ---------------- Figure 07: cluster profiles -------------------------------------------------
sel = []
for g in groups:
    sel += [f for f in M[g].abs().sort_values(ascending=False).index[:6] if f not in sel]
sel += [f for f in M.index if sensor_of(f) == "Subsurface" and f not in sel]     # always show the subsurface (CPT/borehole) rows when they are inputs
src = [sensor_of(f) for f in sel]
order = sorted(range(len(sel)), key=lambda i: (["AHN4", "AHN6", "MLS", "Heli", "Environment", "Subsurface"].index(src[i]), sel[i]))
sel = [sel[i] for i in order]; src = [src[i] for i in order]
H = M.loc[sel, groups].values

fig = plt.figure(figsize=(18, 12))
gs = fig.add_gridspec(2, 2, width_ratios=[3.0, 1.6], height_ratios=[5, 0.7], wspace=0.35, hspace=0.12)
ax = fig.add_subplot(gs[0, 0])
im = ax.imshow(np.clip(H, -3, 3), aspect="auto", cmap="RdBu_r", vmin=-3, vmax=3)
ax.set_yticks(range(len(sel))); ax.set_yticklabels(sel, fontsize=8)
ax.set_xticks(range(len(groups)))
ax.set_xticklabels([f"{'Cluster '+str(g) if g else 'Outliers'}\n{NAMES[g]}\n(n={(lab==g).sum()})" for g in groups], fontsize=8)
ax.xaxis.tick_top()
for i in range(H.shape[0]):
    for j in range(H.shape[1]):
        ax.text(j, i, f"{H[i, j]:.1f}", ha="center", va="center", fontsize=7, color="k" if abs(H[i, j]) < 2 else "w")
for t, s in zip(ax.get_yticklabels(), src):
    t.set_color(GROUP_COL[s])
fig.colorbar(im, ax=ax, fraction=0.03, pad=0.01, label="mean z-score (red = higher than typical)")
ax.set_title("A. What makes each cluster different (6 most distinctive features per cluster, label colour = sensor)", pad=60, fontsize=11)
ax.legend(handles=[Patch(color=c, label=s) for s, c in GROUP_COL.items()], loc="upper center", ncol=5, bbox_to_anchor=(0.5, -0.01), frameon=False, fontsize=9)

# facts table
ax2 = fig.add_subplot(gs[0, 1]); ax2.axis("off")
rows = []
for g in groups:
    m = lab == g
    rows.append([("C" + str(g)) if g else "Out", int(m.sum()), f"{ch[m].min():.0f}-{ch[m].max():.0f}",
                 f"{S.loc[m, 'ahn6_z_median'].median():.1f}", f"{S.loc[m, 'env_glg_left'].median():.1f}",
                 f"{100*(S.loc[m, 'env_soil_5m_dominant']==3).mean():.0f}%"] + ([f"{F.loc[m, 'sub_soft_frac_0_2m'].median():.2f}"] if "sub_soft_frac_0_2m" in F else []))
tb = ax2.table(cellText=rows, colLabels=["cluster", "n", "chainage\n(m)", "height\n(m)", "GLG\nmedian", "soil 5 m\nclass 3"] + (["soft soil\n0-2 m"] if "sub_soft_frac_0_2m" in F else []), loc="upper center", cellLoc="center")
tb.auto_set_font_size(False); tb.set_fontsize(9); tb.auto_set_column_width(list(range(7))); tb.scale(1, 2.2)
for k, g in enumerate(groups):
    tb[(k + 1, 0)].set_facecolor(COL[g]); tb[(k + 1, 0)].get_text().set_color("w")
ax2.set_title("B. Key facts per cluster", fontsize=11)
ax3 = fig.add_subplot(gs[1, :]); ax3.axis("off")
ax3.text(0, 0.9, "How to read: each column is a cluster; each row is a measurement. Red = this cluster has higher values than the typical section, blue = lower (in standard deviations).\n"
         "Names are descriptions of the profile above, not labels from the data (InSAR was not used). 'Height' is the AHN6 median height of the section; GLG is the groundwater level indicator from the geopackage.",
         fontsize=10, va="top", wrap=True)
savefig(fig, "deventer", "07_cluster_profiles", "What each section type looks like: embankment height, groundwater and slope structure separate the clusters", None)

# ---------------- Figure 08: track view ----------------------------------------------------------
tens = np.load(WORK / "profile_tensors.npz", allow_pickle=True)
mid = tens["mid"]; z = tens["mls"][:, :, 0].copy()
z -= np.nanmedian(z[:, np.abs(mid) < 1], axis=1, keepdims=True)
geo = pyogrio.read_dataframe(GPKG, columns=["section_id"])
assert (geo.section_id.values == cl.section_id.values).all()
xy = [np.array(g.coords)[:, :2] for g in geo.geometry]
cen = np.array([a.mean(0) for a in xy])

fig = plt.figure(figsize=(18, 13))
gs = fig.add_gridspec(3, len(groups), height_ratios=[0.7, 2.2, 2.2], hspace=0.38, wspace=0.25)
ax = fig.add_subplot(gs[0, :])
for g in groups:
    m = lab == g
    ax.vlines(ch[m], 0, 1, color=COL[g], lw=1.6)
ax.set_yticks([]); ax.set_xlim(0, ch.max()); ax.set_xlabel("chainage (m)")
ax.set_title("A. Section type along the track")
pass
ax = fig.add_subplot(gs[1, :])
for g in groups:
    m = lab == g
    lc = LineCollection([xy[i] for i in np.where(m)[0]], colors=COL[g], linewidths=3 if g else 5)
    ax.add_collection(lc)
ax.autoscale(); ax.set_aspect("equal"); ax.set_xlabel("RD x (m)"); ax.set_ylabel("RD y (m)")
for g in groups[:-1]:
    i = np.argmin(np.abs(ch - np.median(ch[lab == g])))
    ax.annotate(f"C{g}", cen[i], fontsize=11, fontweight="bold", color=COL[g], xytext=(0, 14), textcoords="offset points", ha="center")
ax.set_title("B. Map of the track (RD New)")
ax.legend(handles=[Patch(color=COL[g], label=f"{'C'+str(g) if g else 'Outlier'}{': ' + NAMES[g].replace(chr(10), ' ') if NAMES[g] else ''}") for g in groups], loc="lower right", fontsize=10)
rng = np.random.default_rng(1)
for k, g in enumerate(groups):
    a = fig.add_subplot(gs[2, k])
    idx = np.where(lab == g)[0]
    if len(idx) == 0:
        a.axis("off"); continue
    zc = np.where(np.abs(z) > 1.5, np.nan, z)  # drop catenary/mast returns
    for i in rng.choice(idx, min(10, len(idx)), replace=False):
        a.plot(mid, zc[i], color=COL[g], lw=0.7, alpha=0.5)
    a.fill_between(mid, np.nanpercentile(zc[idx], 10, axis=0), np.nanpercentile(zc[idx], 90, axis=0), color=COL[g], alpha=0.15)
    a.plot(mid, np.nanmedian(zc[idx], axis=0), color="k", lw=2.2)
    a.set_title(f"{'C'+str(g) if g else 'Outliers'}  (n={len(idx)})", color=COL[g], fontweight="bold")
    a.set_xlabel("distance from axis (m)" if len(groups) <= 5 else "across track (m)")
    if k == 0:
        a.set_ylabel("MLS height rel. to axis (m)")
    a.set_ylim(-1.5, 2)
savefig(fig, "deventer", "08_track_view", "Where the section types occur and what a cross-section of each looks like",
        "Panel C: thin lines = 10 random sections of the cluster, black = median, shaded = 10-90% range; MLS height relative to the track axis (returns above 1.5 m, e.g. catenary and masts, removed).")

# ---------------- Figure 09: contiguity ----------------------------------------------------------
def runs(l):
    b = np.flatnonzero(np.diff(l) != 0) + 1
    seg = np.split(l, b)
    return np.array([len(s) for s in seg]), np.array([s[0] for s in seg])


def same_frac(l):
    return (l[1:] == l[:-1]).mean()


obs_same = same_frac(lab); ro, lo = runs(lab)
NS = 500
rng = np.random.default_rng(0)
null_same = np.array([same_frac(rng.permutation(lab)) for _ in range(NS)])
null_runs = np.concatenate([runs(rng.permutation(lab))[0] for _ in range(50)])
print(f"neighbour agreement: observed {obs_same:.3f}, shuffled {null_same.mean():.3f} (max {null_same.max():.3f})")
print(f"number of runs: observed {len(ro)}, shuffled ~{len(null_runs)/50:.0f}; median run {np.median(ro):.0f} vs {np.median(null_runs):.0f}; longest {ro.max()} ({ro.max()*5} m)")

fig, ax = plt.subplots(1, 3, figsize=(19, 6))
a = ax[0]
a.hist(null_same, bins=30, color="#bbbbbb", label="shuffled sections (no spatial order)")
a.axvline(obs_same, color="crimson", lw=2.5, label=f"observed = {obs_same:.2f}")
a.set_xlabel("fraction of neighbouring sections in the same cluster"); a.set_ylabel("number of shuffles"); a.legend(fontsize=9)
a.set_title("A. Neighbours share their cluster")
a = ax[1]
bins = np.unique(np.round(np.logspace(0, np.log10(max(ro.max(), null_runs.max()) + 1), 20)))
a.hist(null_runs, bins=bins, color="#bbbbbb", alpha=0.9, weights=np.full(len(null_runs), 1 / 50), label="shuffled")
a.hist(ro, bins=bins, color="crimson", alpha=0.6, label="observed")
a.set_xscale("log"); a.set_yscale("log"); a.set_xlabel("run length (consecutive sections in same cluster, 1 = 5 m)"); a.set_ylabel("number of runs")
a.legend(); a.set_title("B. Runs are much longer than by chance")
a = ax[2]
for k, g in enumerate(groups):
    r = ro[lo == g]
    a.bar(k, np.median(r) * 5 if len(r) else 0, color=COL[g], alpha=0.5)
    a.scatter(np.full(len(r), k) + rng.uniform(-0.2, 0.2, len(r)), r * 5, s=8, color=COL[g])
a.set_xticks(range(len(groups))); a.set_xticklabels([("C" + str(g)) if g else "Out" for g in groups]); a.set_yscale("log")
a.set_ylabel("run length (m); bar = median, dots = each run"); a.set_title("C. Run lengths per cluster")
fig.tight_layout(rect=(0, 0.08, 1, 0.94))
savefig(fig, "deventer", "09_contiguity", f"The clusters form continuous stretches of track ({obs_same*100:.0f}% of neighbours share a cluster)",
        "The clustering never used position, yet neighbouring 5 m sections end up together far more than expected if section order were random. "
        "This is evidence that the clusters follow real, physically continuous track conditions; it is not a validation of what causes them.")
