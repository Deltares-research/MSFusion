"""Figure 11: all satellite points (PS) on or next to the track, grouped by the cluster of the section they fall in.

Same point selection as figure 16 (within 15 m of the track). Boxes = quartiles of all PS in the cluster, whiskers = 5-95 %.
eta2 = between-cluster share of the PS variance; the grey reference is the 95th percentile of the same statistic after circularly shifting the
cluster labels along the track (keeps the section blocks intact), so it shows what contiguous blocks would explain by chance.
"""
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from src.common.cl_common import *


def eta2(v, g):
    ok = np.isfinite(v)
    v, g = v[ok], g[ok]
    cnt = np.bincount(g); s = np.bincount(g, v)
    mean = s / np.maximum(cnt, 1)
    ssb = (cnt * (mean - v.mean()) ** 2).sum()
    return ssb / ((v - v.mean()) ** 2).sum()


def ps_by_cluster(site, ch, lab, ps_ch, ps_v, ps_per, ylabel, title, vel_text, COL, tick, groups, seed=0):
    style()
    sec = np.clip(np.searchsorted(ch, ps_ch), 0, len(ch) - 1)
    sec = np.where(np.abs(ch[np.maximum(sec - 1, 0)] - ps_ch) < np.abs(ch[sec] - ps_ch), np.maximum(sec - 1, 0), sec)
    gps = lab[sec]
    rng = np.random.default_rng(seed)
    obs = eta2(ps_v, gps)
    null = [eta2(ps_v, np.roll(lab, int(s))[sec]) for s in rng.integers(len(lab) // 10, len(lab) - len(lab) // 10, 500)]
    n95 = np.percentile(null, 95)
    pers = sorted(pd.unique(ps_per))
    lo, hi = np.nanpercentile(ps_v, [1, 99])
    gm = np.nanmedian(ps_v)

    fig, ax = plt.subplots(1, 2, figsize=(20, 7.5), sharey=True, gridspec_kw=dict(width_ratios=[1, 1.35], wspace=0.06))
    pos = np.arange(len(groups))
    data = [ps_v[(gps == g) & np.isfinite(ps_v)] for g in groups]
    bp = ax[0].boxplot(data, positions=pos, widths=0.6, whis=(5, 95), showfliers=False, patch_artist=True, medianprops=dict(color="k", lw=2.5))
    for b, g in zip(bp["boxes"], groups):
        b.set_facecolor(COL[g]); b.set_alpha(0.75)
    for p, d in zip(pos, data):
        ax[0].text(p, hi + 0.02 * (hi - lo), f"median\n{np.median(d):.2f}", ha="center", va="bottom", fontsize=10)
    ax[0].set_xticks(pos); ax[0].set_xticklabels([f"{t}\nn = {len(d)} PS\n{(lab == g).sum()} sections" for t, d, g in zip(tick, data, groups)], fontsize=10)
    ax[0].set_title("A. All satellite points per section type", loc="left")
    ax[0].text(0.02, 0.03, f"η² = {obs:.3f}  (chance with contiguous blocks, 95%: {n95:.3f})", transform=ax[0].transAxes, fontsize=11,
               bbox=dict(fc="white", ec="#999", boxstyle="round"))

    w = 0.36
    cols = ["#444444", "#bbbbbb"]
    for k, per in enumerate(pers):
        d = [ps_v[(gps == g) & (ps_per == per) & np.isfinite(ps_v)] for g in groups]
        b = ax[1].boxplot(d, positions=pos + (k - 0.5) * w * 1.05, widths=w, whis=(5, 95), showfliers=False, patch_artist=True,
                          medianprops=dict(color="k", lw=2))
        for bb, g in zip(b["boxes"], groups):
            bb.set_facecolor(COL[g]); bb.set_alpha(0.85 if k == 0 else 0.4); bb.set_edgecolor(cols[0])
        ax[1].text(0.99, 0.97 - 0.05 * k, f"{'solid' if k == 0 else 'light'} = {str(per).replace('_', '-')} (n = {int(np.sum(ps_per == per))})",
                   transform=ax[1].transAxes, ha="right", va="top", fontsize=11)
    ax[1].set_xticks(pos); ax[1].set_xticklabels(tick, fontsize=11)
    ax[1].set_title("B. Same, split by observation period (do both periods agree?)", loc="left")
    for a in ax:
        a.axhline(gm, color="#d62728", ls="--", lw=1.2); a.axhline(0, color="k", lw=0.8)
        a.set_ylim(lo - 0.3, hi + 0.2 * (hi - lo))
    ax[1].text(0.99, 0.97 - 0.05 * len(pers), f"red dashed = global median ({gm:.2f})", transform=ax[1].transAxes, ha="right", va="top", fontsize=11, color="#d62728")
    ax[0].set_ylabel(ylabel)
    fig.subplots_adjust(left=0.06, right=0.99, top=0.88, bottom=0.22)
    savefig(fig, site, "11_insar_by_cluster", title,
            f"Every satellite point (PS) within 15 m of the track, assigned to the section type of the nearest 5 m section. {vel_text} Box = quartiles, whiskers = 5-95 %, line = median, "
            "red dashed = global median. Boxes that overlap strongly mean the section type does not separate the ground motion. InSAR was never used to build the clusters.")
    return obs, n95
