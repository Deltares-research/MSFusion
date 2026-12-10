"""Plots showing steps 2 (detrend) and 3 (clean/scale/clip) of the signature workflow, MLS and AHN6."""
from pathlib import Path
src = (Path(__file__).resolve().parents[2] / "src" / "fusion_baseline" / "s2_signatures.py").read_text()
exec(src.split("# ---- baseline stats")[0])  # reuse X, GEOM, SHAPE, detrend, prep, sensor_cols

from matplotlib.gridspec import GridSpec

feat_list = ["z_std", "roughness_m_r050cm_median", "planarity_r050cm_median", "zrel_outer"]
for s in ("mls", "ahn6"):
    fs = [f"{s}_{f}" for f in feat_list if f"{s}_{f}" in X]

    # Fig 1: raw vs rolling median vs detrended along chainage
    fig, axes = plt.subplots(len(fs), 2, figsize=(18, 2.6 * len(fs)), sharex="col")
    for i, c in enumerate(fs):
        raw = X[c]
        trend = raw.rolling(21, center=True, min_periods=5).median()
        axes[i, 0].plot(ch, raw, lw=0.6, color="grey", label="raw")
        axes[i, 0].plot(ch, trend, lw=1.5, color="crimson", label="rolling median (21 sections, ~100 m)")
        axes[i, 0].set_ylabel(c.replace(f"{s}_", ""), fontsize=7)
        axes[i, 1].plot(ch, raw - trend, lw=0.6, color="navy")
        axes[i, 1].axhline(0, color="k", lw=0.5)
        axes[i, 1].set_ylabel("detrended", fontsize=7)
    axes[0, 0].legend(fontsize=7); axes[0, 0].set_title(f"{s}: step 2a - trend to subtract", fontsize=9)
    axes[0, 1].set_title("step 2b - local departure (input to PCA)", fontsize=9)
    axes[-1, 0].set_xlabel("chainage (m)"); axes[-1, 1].set_xlabel("chainage (m)")
    plt.tight_layout(); plt.savefig(OUT / f"27_detrend_{s}.png", dpi=100); plt.close()

    # Fig 2: distributions through the cleaning steps
    cols = sensor_cols(s)
    d0 = X[cols]
    d1 = detrend(d0).replace([np.inf, -np.inf], np.nan)
    keep = d1.notna().mean() > 0.9
    d2 = d1.loc[:, keep]
    Zs = RobustScaler().fit_transform(SimpleImputer(strategy="median").fit_transform(d2))
    Zc = np.clip(Zs, -8, 8)
    show = [c for c in fs if c in d2.columns][:3]
    fig = plt.figure(figsize=(18, 11))
    gs = GridSpec(3, 4, figure=fig)
    for i, c in enumerate(show):
        j = list(d2.columns).index(c)
        a = fig.add_subplot(gs[i, 0]); a.hist(d0[c].dropna(), 50, color="grey"); a.set_title(f"{c.replace(s+'_','')}: raw", fontsize=8)
        a = fig.add_subplot(gs[i, 1]); a.hist(d2[c].dropna(), 50, color="navy"); a.set_title("detrended", fontsize=8)
        a = fig.add_subplot(gs[i, 2]); a.hist(Zs[:, j], 50, color="teal"); a.set_title("robust-scaled (before clip)", fontsize=8)
        a.axvline(-8, color="r", lw=1); a.axvline(8, color="r", lw=1)
        a = fig.add_subplot(gs[i, 3]); a.hist(Zc[:, j], 50, color="darkorange"); a.set_title("clipped at +-8", fontsize=8)
    plt.suptitle(f"{s}: step 3 - clean / impute / scale / clip (single features)", fontsize=11)
    plt.tight_layout(); plt.savefig(OUT / f"28_scaling_distributions_{s}.png", dpi=100); plt.close()

    # Fig 3: whole feature matrix before / after + missingness + clipping share
    fig, ax = plt.subplots(1, 3, figsize=(20, 7), gridspec_kw={"width_ratios": [1, 1, 0.6]})
    miss = d1.isna().mean().sort_values(ascending=False)
    ax[0].barh(range(len(miss)), miss.values, color=["crimson" if v > 0.1 else "grey" for v in miss.values])
    ax[0].set_yticks(range(len(miss))); ax[0].set_yticklabels([c.replace(s + "_", "") for c in miss.index], fontsize=6)
    ax[0].axvline(0.1, color="r", ls="--"); ax[0].set_title("fraction missing after detrend (red = dropped)", fontsize=9)
    im = ax[1].imshow(Zc.T, aspect="auto", cmap="RdBu_r", vmin=-4, vmax=4, extent=[ch.min(), ch.max(), len(d2.columns), 0])
    ax[1].set_yticks(np.arange(len(d2.columns)) + 0.5); ax[1].set_yticklabels([c.replace(s + "_", "") for c in d2.columns], fontsize=6)
    ax[1].set_xlabel("chainage (m)"); ax[1].set_title("final PCA input (scaled, clipped; colour limited to +-4)", fontsize=9)
    plt.colorbar(im, ax=ax[1], shrink=0.6)
    clipped = (np.abs(Zs) > 8).mean(axis=0)
    o = np.argsort(clipped)[::-1][:25]
    ax[2].barh(range(len(o)), clipped[o] * 100, color="darkorange")
    ax[2].set_yticks(range(len(o))); ax[2].set_yticklabels([d2.columns[i].replace(s + "_", "") for i in o], fontsize=6)
    ax[2].set_title("% of sections clipped at +-8 (top 25)", fontsize=9)
    plt.tight_layout(); plt.savefig(OUT / f"29_feature_matrix_{s}.png", dpi=100); plt.close()
    print(s, "features", d0.shape[1], "->", d2.shape[1], "| clipped share", round(float((np.abs(Zs) > 8).mean()) * 100, 2), "%")
