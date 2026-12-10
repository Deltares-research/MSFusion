"""Deventer: correlation matrix and chainage view of the cleaned PCA input features, grouped by feature family."""
import re
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from src.common.cl_common import *

style()
F = pd.read_csv(WORK / "cl_features_deventer.csv")
ch = F.chainage_m.values
X = F.drop(columns=["section_id", "chainage_m"])

FAMILIES = ["Height & profile shape", "Point density & coverage", "Roughness & local variation", "Surface shape & intensity", "Heli height change", "Environment"]


def suffix(c):
    return re.sub(r"^(ahn4|ahn6|mls|heli20\d\d|env|heli_dzm)_?", "", c)


def family(c):
    s = suffix(c)
    if c.startswith("env_"): return "Environment"
    if c.startswith("heli_dzm"): return "Heli height change"
    if re.search(r"zrel|crown_slope", s): return "Height & profile shape"
    if re.search(r"valid_fraction|median_neighbors|dens|empty_bins|capped|edge_fraction", s): return "Point density & coverage"
    if re.search(r"roughness|^rough_|surface_variation|omnivariance|^eig\d|signed_plane", s): return "Roughness & local variation"
    return "Surface shape & intensity"


def sensor_label(c):
    m = re.match(r"heli(20\d\d)", c)
    return f"Heli {m[1]}" if m else ("Heli" if c.startswith("heli_dzm") else sensor_of(c))


SENS_ORDER = ["AHN4", "AHN6", "MLS", "Heli 2020", "Heli 2024", "Heli 2026", "Heli", "Environment"]
SCOL = {"AHN4": "#1f77b4", "AHN6": "#2ca02c", "MLS": "#ff7f0e", "Heli 2020": "#c5b0d5", "Heli 2024": "#9467bd", "Heli 2026": "#5b3a8c", "Heli": "#9467bd", "Environment": "#8c564b"}
meta = pd.DataFrame({"col": X.columns})
meta["fam"] = meta.col.map(family); meta["sens"] = meta.col.map(sensor_label); meta["suf"] = meta.col.map(suffix)
meta["fi"] = meta.fam.map(FAMILIES.index); meta["si"] = meta.sens.map(SENS_ORDER.index)
meta = meta[meta.fam != "Point density & coverage"]
meta = meta.sort_values(["fi", "suf", "si"]).reset_index(drop=True)   # same measurement from different sensors sit next to each other
print(meta.groupby("fam").size().reindex(FAMILIES).to_dict())
Xo = X[meta.col]
label = [f"{s} | {u}" for s, u in zip(meta.sens, meta.suf)]

# ---------------- correlation matrix ----------------
C = Xo.corr(method="spearman").values
bounds = np.flatnonzero(np.diff(meta.fi.values)) + 1
edges = np.r_[0, bounds, len(meta)]
fig, ax = plt.subplots(figsize=(15.5, 14))
im = ax.imshow(C, cmap="RdBu_r", vmin=-1, vmax=1, interpolation="nearest"); ax.grid(False)
for b in bounds:
    ax.axhline(b - 0.5, color="k", lw=1); ax.axvline(b - 0.5, color="k", lw=1)
mid = (edges[:-1] + edges[1:]) / 2
ax.set_xticks(mid); SHORT = {"Heli height change": "Heli\nchange", "Environment": "Env."}
ax.set_xticklabels([SHORT.get(FAMILIES[i], FAMILIES[i].replace(" & ", "\n& ")) for i in meta.groupby("fi").size().index], fontsize=14)
ax.set_yticks(mid); ax.set_yticklabels([FAMILIES[i] for i in meta.groupby("fi").size().index], fontsize=14)
ax.xaxis.tick_top()
ax.tick_params(length=0)
# sensor colour strips
for k, s in enumerate(meta.sens):
    ax.add_patch(plt.Rectangle((-4.5, k - 0.5), 3, 1, color=SCOL[s], clip_on=False, lw=0))
    ax.add_patch(plt.Rectangle((k - 0.5, len(meta) + 1.5), 1, 3, color=SCOL[s], clip_on=False, lw=0))
cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02); cb.set_label("Spearman correlation", fontsize=14); cb.ax.tick_params(labelsize=13)
ax.legend(handles=[Patch(color=SCOL[s], label=s) for s in SENS_ORDER if s in set(meta.sens)], loc="upper center", bbox_to_anchor=(0.5, -0.04), ncol=7, frameon=False, fontsize=13)
fig.tight_layout(rect=(0, 0.04, 1, 0.95))
savefig(fig, "deventer", "13_correlation_matrix", f"Correlation between the {len(meta)} features that go into the PCA",
        "Features are grouped by family (black lines); inside a family the same measurement from different sensors sits side by side (coloured strips = sensor). Red blocks on the diagonal = redundant features that PCA merges into one axis; "
        "red between families or sensors = the same track property seen in different ways. Spearman rank correlation, pairwise over sections.")


# ---------------- chainage view (raw values) ----------------
# Each measurement (e.g. zrel_core) shares one colour scale across its sensors; the range is printed at the right.
# Soil and InSAR are shown for context only: they are not PCA inputs (InSAR is validation only).
ins = pd.read_csv(WORK / "insar_cols_deventer.csv")
raw = load_deventer_raw()[1]
assert len(raw) == len(F) == len(ins)
def sname(c):
    m = re.match(r"insar_(\d+)_(\d+)_IW\d_VV_(\d{4})_(\d{4})_", c)
    return f"{m[1]}/{m[2]}  {m[3]}-{m[4][2:]}"
ivel = [c for c in ins.columns if c.endswith("_velocity_median")]
istd = [c for c in ins.columns if c.endswith("_velocity_std")]
soil = ["env_soil_5m_dominant", "env_soil_12m_dominant"]

# block = (title, labels, colours, matrix, kind) ; kind: "meas" per-measurement scale, "sym" shared symmetric, "cat" categorical, "seq" shared sequential
blocks = []
for i in sorted(meta.fi.unique()):
    m = meta[meta.fi == i]
    blocks.append((f"{FAMILIES[i]} ({len(m)} PCA features)", [f"{s} | {u}" for s, u in zip(m.sens, m.suf)], [SCOL[s] for s in m.sens],
                   Xo[m.col].values, "meas", list(m.suf)))
blocks.append(("Soil class (context, not a PCA input)", ["5 m depth", "12 m depth"], ["#555"] * 2, raw[soil].values, "cat", None))
blocks.append(("InSAR median velocity, mm/yr (validation only)", [sname(c) for c in ivel], ["#555"] * len(ivel), ins[ivel].values, "sym", None))
blocks.append(("InSAR velocity std, mm/yr (validation only)", [sname(c) for c in istd], ["#555"] * len(istd), ins[istd].values, "seq", None))

ROW = 0.21
fig, axs = plt.subplots(len(blocks), 1, figsize=(22, ROW * sum(len(b[1]) for b in blocks) + 1.0 * len(blocks) + 2.5), sharex=True,
                        gridspec_kw={"height_ratios": [len(b[1]) + 1.5 for b in blocks], "hspace": 0.5, "left": 0.2, "right": 0.9, "top": 0.97, "bottom": 0.06})
for a, (title, labs, cols, M, kind, suf) in zip(axs, blocks):
    n = len(labs); D = np.array(M, float).copy(); cmap = "viridis"; extra = None
    if kind == "meas":
        txt = []
        for s in dict.fromkeys(suf):
            idx = [k for k, u in enumerate(suf) if u == s]
            lo, hi = np.nanpercentile(D[:, idx], [2, 98])
            if hi <= lo: hi = lo + 1e-9
            D[:, idx] = (D[:, idx] - lo) / (hi - lo)
            txt.append((np.mean(idx), f"{lo:.3g} to {hi:.3g}"))
        vmin, vmax = 0, 1; extra = txt
        if title.startswith("Heli height change"): cmap = "viridis"
    elif kind == "cat":
        cmap = plt.matplotlib.colors.ListedColormap(["#b8d8f0", "#e4b363", "#8b5e34"]); D = D - 1; vmin, vmax = -0.5, 2.5
    elif kind == "sym":
        lim = np.nanpercentile(np.abs(D), 98); vmin, vmax = -lim, lim; cmap = "RdBu"
    else:
        vmin, vmax = np.nanpercentile(D, [2, 98])
    im = a.imshow(D.T, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest", extent=[ch.min(), ch.max(), n - 0.5, -0.5]); a.grid(False)
    a.set_yticks(range(n)); a.set_yticklabels(labs, fontsize=10)
    for t, c in zip(a.get_yticklabels(), cols): t.set_color(c)
    a.set_title(title, loc="left", fontsize=17, fontweight="bold"); a.tick_params(axis="x", labelsize=13)
    if extra:
        for pos, tx in extra:
            a.text(1.005, pos, tx, transform=a.get_yaxis_transform(), fontsize=9, va="center", ha="left", color="#333")
        a.text(1.005, -1.2, "colour range per measurement\n(low = dark, high = yellow)", transform=a.get_yaxis_transform(), fontsize=9, color="#333", va="center")
    elif kind == "cat":
        a.text(1.005, 0.5, "soil class 2 (light)\nclass 3 (brown)", transform=a.transAxes, fontsize=10, va="center")
    else:
        pos = a.get_position(); cax = fig.add_axes([pos.x1 + 0.005, pos.y0, 0.008, pos.height])
        cb = fig.colorbar(im, cax=cax); cb.ax.tick_params(labelsize=11); cb.set_label("mm/yr", fontsize=11)
axs[-1].set_xlabel("chainage (m)", fontsize=15)
fig.legend(handles=[Patch(color=SCOL[s], label=s) for s in SENS_ORDER if s in set(meta.sens)], loc="lower center", bbox_to_anchor=(0.5, 0.025), ncol=7, frameon=False, fontsize=14)
savefig(fig, "deventer", "14_features_along_chainage", "Raw PCA input features along the track, plus soil and InSAR for context",
        "Raw (unscaled) values, one row per feature (label colour = sensor), one column per 5 m section. Rows of the same measurement from different sensors share one colour scale (range printed at the right), so they compare directly. "
        "Soil and InSAR (grey labels) are not PCA inputs; InSAR is used only to validate clusters. Point density features are left out. Blank = no data.")

# ---------------- covariance matrix of the scaled PCA input (what PCA decomposes) ----------------
S = pd.read_csv(WORK / "cl_scaled_raw_deventer.csv")
allcols = [c for c in X.columns if c in S.columns]
covfull = S[allcols].cov()
covfull.to_csv(WORK / "cl_covariance_deventer.csv")
print("covariance csv:", covfull.shape, "->", WORK / "cl_covariance_deventer.csv")
Cv = S[list(meta.col)].cov().values
lim = np.percentile(np.abs(Cv[~np.eye(len(Cv), dtype=bool)]), 99)
fig, ax = plt.subplots(figsize=(15.5, 14))
im = ax.imshow(Cv, cmap="RdBu_r", vmin=-lim, vmax=lim, interpolation="nearest"); ax.grid(False)
for b in bounds:
    ax.axhline(b - 0.5, color="k", lw=1); ax.axvline(b - 0.5, color="k", lw=1)
ax.set_xticks(mid); ax.set_xticklabels([SHORT.get(FAMILIES[i], FAMILIES[i].replace(" & ", "\n& ")) for i in meta.groupby("fi").size().index], fontsize=14)
ax.set_yticks(mid); ax.set_yticklabels([FAMILIES[i] for i in meta.groupby("fi").size().index], fontsize=14)
ax.xaxis.tick_top(); ax.tick_params(length=0)
for k, s in enumerate(meta.sens):
    ax.add_patch(plt.Rectangle((-4.5, k - 0.5), 3, 1, color=SCOL[s], clip_on=False, lw=0))
    ax.add_patch(plt.Rectangle((k - 0.5, len(meta) + 1.5), 1, 3, color=SCOL[s], clip_on=False, lw=0))
cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02); cb.set_label("covariance of scaled features", fontsize=14); cb.ax.tick_params(labelsize=13)
ax.legend(handles=[Patch(color=SCOL[s], label=s) for s in SENS_ORDER if s in set(meta.sens)], loc="upper center", bbox_to_anchor=(0.5, -0.04), ncol=7, frameon=False, fontsize=13)
fig.tight_layout(rect=(0, 0.04, 1, 0.95))
savefig(fig, "deventer", "13b_covariance_matrix", "Covariance matrix of the scaled PCA input features (step 2 of PCA)",
        "Covariance of the standardised (mean/std) features (after sensor weighting), same order as the correlation matrix. This is the matrix whose eigenvectors become the principal components. "
        "Colour range clipped at the 99th percentile of off-diagonal values; diagonal = variance. Point density features are hidden here but included in the saved CSV (work\\cl_covariance_deventer.csv, all PCA features).")
