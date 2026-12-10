"""1:1 plot of out-of-fold predictions vs observed InSAR velocity per section (xgboost, spatial block CV)."""
import os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from xgboost import XGBRegressor
from src.common.reg_cv import load, smooth, folds, OUT, BLOCK_M

W = int(os.environ.get("WIN", 21))
SETS = ["change (noise-aware)", "change + env + subsurface", "position only (chainage)"]


def oof(ch, y, D, cols, static, w):
    yw = pd.Series(y).rolling(w, center=True, min_periods=1).mean().values if w > 1 else y.copy()
    X = smooth(D[cols], w, static).values
    Z = (X - X.mean(0)) / np.where(X.std(0) == 0, 1, X.std(0))
    have = ~np.isnan(y)
    pred = np.full(len(y), np.nan); base = np.full(len(y), np.nan)
    for tr, te in folds(ch, w):
        trm, tem = tr & have, te & have
        if trm.sum() < 30 or tem.sum() < 5:
            continue
        m = XGBRegressor(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.5,
                         min_child_weight=10, n_jobs=-1, random_state=0).fit(Z[trm], yw[trm])
        pred[tem] = m.predict(Z[tem]); base[tem] = yw[trm].mean()
    return yw, pred, base


def main():
    sites = ["deventer", "dronten"]
    fig, ax = plt.subplots(2, 3, figsize=(15, 9.5))
    for r, site in enumerate(sites):
        ch, y, D, sets, static = load(site)
        for c, name in enumerate(SETS):
            a = ax[r, c]
            yw, p, b = oof(ch, y, D, sets[name], static, W)
            e = ~np.isnan(p)
            r2 = 1 - np.sum((yw[e] - p[e]) ** 2) / np.sum((yw[e] - b[e]) ** 2)
            lo, hi = np.nanmin([yw[e].min(), p[e].min()]), np.nanmax([yw[e].max(), p[e].max()])
            a.scatter(yw[e], p[e], s=9, alpha=0.5, color="#1f77b4")
            a.plot([lo, hi], [lo, hi], "k--", lw=1, label="perfect prediction (1:1)")
            a.set_xlim(lo, hi); a.set_ylim(lo, hi); a.set_aspect("equal")
            a.set_xlabel("observed InSAR velocity of the section (mm/yr)")
            a.set_ylabel("predicted on held-out block (mm/yr)")
            a.set_title(f"{site.title()}: {name}\nR$^2$ = {r2:.2f}, Spearman = {spearmanr(yw[e], p[e])[0]:.2f}, n = {e.sum()}", fontsize=11)
            a.grid(alpha=.3)
            if r == 0 and c == 0:
                a.legend(loc="upper left", fontsize=9)
            print(site, name, f"R2 {r2:.3f}", flush=True)
    fig.suptitle(f"Predicted vs observed InSAR velocity (xgboost, {BLOCK_M} m held-out blocks, {W * 5} m smoothing)", fontweight="bold", x=0.01, ha="left", fontsize=15)
    fig.text(0.01, 0.005, "Each dot is a 5 m section predicted by a model that never saw that part of the track. Points on the dashed line = perfect. "
             "A flat cloud (prediction almost constant whatever the observation) = no predictive information. R$^2$ <= 0 = no better than predicting the mean.",
             fontsize=9.5, color="#444", wrap=True)
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    f = OUT / f"pred_vs_obs_block{BLOCK_M}_win{W * 5}m.png"
    fig.savefig(f, dpi=150)
    print("saved", f)


if __name__ == "__main__":
    main()
