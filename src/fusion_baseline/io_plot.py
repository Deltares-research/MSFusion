"""Input / output picture of the regression test: what goes in (features per 5 m section) and what is predicted (InSAR velocity per section)."""
import sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.common.reg_cv import load, OUT, BLOCK_M, NFOLD
from src.common.cl_common import sensor_of

PICK = {
    "deventer": [("INPUT  change (AHN6 - AHN4), outer slope [m]", "nz_ahn6_chg_zrel_outer", "#9467bd"),
                 ("INPUT  change (helicopter 2020-2026), mid-slope [m]", "nz_heli_dzm_2020_26_mid", "#9467bd"),
                 ("INPUT  environment: groundwater level indicator", "env_glg_left", "#8c564b"),
                 ("INPUT  subsurface: soft fraction 0-2 m (nearest CPT/borehole)", "sub_soft_frac_0_2m", "#e377c2")],
    "dronten": [("INPUT  change (AHN5 - AHN4), median height [m]", "nz_ahn5_chg_z_median", "#9467bd"),
                ("INPUT  change (MLS - AHN5), median height [m]", "nz_mls_chg_z_median", "#9467bd"),
                ("INPUT  environment: groundwater level indicator", "env_glg_left", "#8c564b"),
                ("INPUT  subsurface: soft fraction 0-2 m (nearest CPT/borehole)", "sub_soft_frac_0_2m", "#e377c2")],
}


def main(site):
    ch, y, D, sets, _ = load(site)
    rows = [r for r in PICK[site] if r[1] in D.columns]
    n = len(rows) + 2
    fig, ax = plt.subplots(n, 1, figsize=(16, 2.1 * n + 1.5), sharex=True,
                           gridspec_kw={"height_ratios": [1] * len(rows) + [1.6, 0.35]})
    for a, (lab, col, c) in zip(ax, rows):
        a.plot(ch, D[col].values, color=c, lw=0.8)
        a.set_ylabel(lab, fontsize=9, rotation=0, ha="right", va="center")
    a = ax[len(rows)]
    ok = ~np.isnan(y)
    a.scatter(ch[ok], y[ok], s=7, color="crimson")
    a.axhline(np.nanmedian(y), color="k", lw=0.8, ls="--")
    a.set_ylabel("OUTPUT (to predict)\nInSAR velocity of the\nsection [mm/yr]\n(median of all satellite\npoints within 15 m)", fontsize=9, rotation=0, ha="right", va="center", color="crimson")
    a.text(0.995, 0.93, f"{ok.sum()} of {len(ch)} sections have >= 3 satellite points", transform=a.transAxes, ha="right", va="top", fontsize=9)
    s = ax[-1]
    fid = (ch // BLOCK_M).astype(int) % NFOLD
    cols = plt.cm.Set2(np.arange(NFOLD))
    s.scatter(ch, np.zeros_like(ch), c=cols[fid], marker="|", s=900)
    s.set_yticks([]); s.set_ylabel("held-out block\n(cross-validation)", fontsize=9, rotation=0, ha="right", va="center")
    s.set_xlabel("chainage (m)")
    for a in ax[:-1]:
        for k in (a.spines["top"], a.spines["right"]):
            k.set_visible(False)
    fig.suptitle(f"{site.title()}: what goes in and what we try to predict", fontweight="bold", x=0.01, ha="left", fontsize=15)
    fig.text(0.01, 0.005, "Model: features of a 5 m section (purple/brown/pink rows, plus the sensor features not shown) -> InSAR velocity of that section (red). "
             "InSAR is never an input. Each coloured block in the bottom strip is held out in turn: the model is trained on the other blocks and must predict the held-out ones. "
             "If the features carry information about InSAR movement, the predictions on held-out blocks beat simply predicting the mean.",
             fontsize=9.5, color="#444", wrap=True)
    fig.tight_layout(rect=(0.12, 0.06, 1, 0.95))
    fig.savefig(OUT / f"io_{site}.png", dpi=150)
    print("saved", OUT / f"io_{site}.png")


if __name__ == "__main__":
    for s in (sys.argv[1:] or ["deventer", "dronten"]):
        main(s)
