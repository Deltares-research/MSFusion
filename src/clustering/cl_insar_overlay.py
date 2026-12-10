"""InSAR overlay on the PCA space (figures 04b-d) and a PCA re-run that includes InSAR as inputs (folder deventer_with_insar)."""
import re
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from src.common.cl_common import *

style()
sc = pd.read_csv(WORK / "cl_pca_scores_raw_deventer.csv")
ins = pd.read_csv(WORK / "insar_cols_deventer.csv")
assert (sc.section_id.values == ins.section_id.values).all()
ch = sc.chainage_m.values
stems = sorted({re.sub(r"_(n_points|n_velocity_valid|median_distance_m|velocity_\w+)$", "", c) for c in ins.columns if c.startswith("insar_")})
print(len(stems), stems)


def short(s):
    m = re.match(r"insar_(\d+)_(\d+)_(IW\d)_VV_(\d{4})_(\d{4})", s)
    return f"track {m[1]}/{m[2]} {m[3]}\n{m[4]}-{m[5]}"


params = [("velocity_median", "InSAR median velocity (mm/yr)", "RdBu", "04b_pca_insar_velocity", True),
          ("velocity_std", "InSAR velocity spread within a section (std, mm/yr)", "viridis", "04c_pca_insar_std", False),
          ("median_distance_m", "Distance from section to its InSAR points (m)", "magma", "04d_pca_insar_distance", False)]
for suf, label, cmap, name, diverging in params:
    fig, axes = plt.subplots(2, 4, figsize=(18, 9.5), sharex=True, sharey=True)
    for a, s in zip(axes.ravel(), stems):
        v = ins[f"{s}_{suf}"].values
        ok = np.isfinite(v)
        a.scatter(sc.PC1[~ok], sc.PC2[~ok], s=5, c="#cccccc", lw=0)
        lo, hi = np.nanpercentile(v, [5, 95])
        if diverging:
            lim = max(abs(lo), abs(hi)); lo, hi = -lim, lim
        h = a.scatter(sc.PC1[ok], sc.PC2[ok], s=7, c=v[ok], cmap=cmap, vmin=lo, vmax=hi, lw=0)
        a.set_title(f"{short(s)}  (n={ok.sum()})", fontsize=9)
        fig.colorbar(h, ax=a, pad=0.01)
    for a in axes[1]:
        a.set_xlabel("PC1")
    for a in axes[:, 0]:
        a.set_ylabel("PC2")
    savefig(fig, "deventer", name, f"PCA space coloured by InSAR: {label}",
            "Same PC1/PC2 plane as figure 04C; each panel is one InSAR source. Grey = no InSAR data for that section. "
            "InSAR was NOT used to build the PCA, so any colour pattern means the ground-measured features and InSAR share structure. Colour scale clipped to the 5-95th percentile.")

# --- Re-run PCA with InSAR as an extra input group -------------------------------------------
S = pd.read_csv(WORK / "cl_scaled_raw_deventer.csv").drop(columns=["section_id"])
cols = [f"{s}_{p}" for s in stems for p in ("velocity_median", "velocity_std", "median_distance_m")]
I = ins[cols]
miss = I.isna().mean()
I = I.fillna(I.median())
I = ((I - I.mean()) / I.std(ddof=0).replace(0, np.nan)).fillna(0) / np.sqrt(I.shape[1])
src_base = np.array([sensor_of(c) for c in S.columns])
Xb, Xi = S.values, np.hstack([S.values, I.values])
pb, pi = PCA(40).fit(Xb), PCA(40).fit(Xi)
Zb, Zi = pb.transform(Xb), pi.transform(Xi)
print("PCs for 90%: without", int(np.searchsorted(np.cumsum(pb.explained_variance_ratio_), .9)) + 1,
      " with", int(np.searchsorted(np.cumsum(pi.explained_variance_ratio_), .9)) + 1, "(of 40 computed)")
print("InSAR NaN fraction (mean over input columns):", round(miss.mean(), 2))
# how much each InSAR param contributes to PC1-4
srcs_all = list(src_base) + ["InSAR"] * I.shape[1]
share = pd.DataFrame({g: (pi.components_[:6][:, np.array(srcs_all) == g] ** 2).sum(1) for g in ["AHN4", "AHN6", "MLS", "Heli", "Environment", "InSAR"]})
print(share.round(2))
C = np.abs(np.corrcoef(Zb[:, :6].T, Zi[:, :6].T)[:6, 6:])
print("max |corr| of each original PC with the with-InSAR PCs:", C.max(1).round(2))

GROUP = dict(GROUP_COL, InSAR="#d62728")
fig, ax = plt.subplots(2, 3, figsize=(18, 10))
a = ax[0, 0]
a.plot(range(1, 31), 100 * np.cumsum(pb.explained_variance_ratio_[:30]), "o-", color="#888", ms=3, label="without InSAR")
a.plot(range(1, 31), 100 * np.cumsum(pi.explained_variance_ratio_[:30]), "o-", color="#d62728", ms=3, label="with InSAR")
a.axhline(90, color="k", ls="--", lw=0.8); a.set_xlabel("number of principal components"); a.set_ylabel("cumulative variance (%)")
a.set_title("A. Variance explained"); a.legend()
a = ax[0, 1]
bot = np.zeros(10)
for g in GROUP:
    v = share[g].values if g in share else np.zeros(6)
    v = np.array([(pi.components_[k][np.array(srcs_all) == g] ** 2).sum() for k in range(10)])
    a.bar(range(1, 11), v, bottom=bot, color=GROUP[g], label=g); bot += v
a.set_xticks(range(1, 11)); a.set_xlabel("principal component"); a.set_ylabel("share of component"); a.set_ylim(0, 1.15)
a.legend(ncol=3, fontsize=8, loc="upper center", frameon=False); a.set_title("B. Source share per component (with InSAR)")
a = ax[0, 2]
h = a.scatter(Zi[:, 0], Zi[:, 1], c=ch, cmap="turbo", s=6, lw=0); fig.colorbar(h, ax=a, label="chainage (m)")
a.set_xlabel(f"PC1 ({100*pi.explained_variance_ratio_[0]:.1f}%)"); a.set_ylabel(f"PC2 ({100*pi.explained_variance_ratio_[1]:.1f}%)"); a.set_title("C. Sections in PC space (with InSAR)")
a = ax[1, 0]
im = a.imshow(C, vmin=0, vmax=1, cmap="Reds", aspect="auto")
a.set_xticks(range(6)); a.set_xticklabels([f"PC{i+1}" for i in range(6)]); a.set_yticks(range(6)); a.set_yticklabels([f"PC{i+1}" for i in range(6)])
for i in range(6):
    for j in range(6):
        a.text(j, i, f"{C[i, j]:.2f}", ha="center", va="center", fontsize=8)
a.set_xlabel("PCs with InSAR"); a.set_ylabel("PCs without InSAR"); a.set_title("D. Are the components the same? |correlation|")
ax[1, 1].remove(); ax[1, 2].remove()
a = fig.add_subplot(2, 3, (5, 6))
off = 0
for k, c in zip(range(4), ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]):
    a.plot(ch, Zi[:, k] / Zi[:, k].std() + off, color=c, lw=0.8, label=f"PC{k+1} ({100*pi.explained_variance_ratio_[k]:.1f}%)"); off -= 6
a.set_yticks([]); a.set_xlabel("chainage (m)"); a.legend(ncol=4, loc="upper right", fontsize=9); a.set_title("E. First four components along the track (with InSAR)")
savefig(fig, "deventer_with_insar", "04_pca_with_insar",
        "PCA re-run with InSAR as an input: PC1-PC4 stay the same (PC3/PC4 swap); extra components are InSAR-only noise",
        f"InSAR inputs = velocity median, velocity std and distance for 8 sources ({len(cols)} columns), missing values median-filled, standardised (mean/std), weighted as one equal-weight sensor group. Compare with figure 04 (without InSAR).")
pd.concat([sc[["section_id", "chainage_m"]], pd.DataFrame(Zi[:, :30], columns=[f"PC{i+1}" for i in range(30)])], axis=1).to_csv(
    WORK / "cl_pca_scores_raw_with_insar_deventer.csv", index=False)
