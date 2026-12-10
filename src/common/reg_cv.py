"""Regression test: can section features (change, environment, subsurface, sensors) predict the InSAR velocity of a 5 m section?
Spatial block cross-validation (500 m blocks, buffer between train and test), for several smoothing windows.
Usage: python reg_cv.py [deventer|dronten ...]"""
import sys, warnings
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from xgboost import XGBRegressor
from src.common.cl_common import sensor_of, HERE

warnings.filterwarnings("ignore")
WINDOWS = [1, 5, 11, 21, 41, 81]    # sections of 5 m
import os
BLOCK_M, NFOLD = int(os.environ.get("BLOCK_M", 500)), 5
TAG = "" if BLOCK_M == 500 else f"_block{BLOCK_M}"
OUT = HERE / "clustering_figures" / "regression_cv"
OUT.mkdir(parents=True, exist_ok=True)


def load(site):
    if site == "deventer":
        full = pd.read_csv(HERE / "work_sub/ALL+SUB/cl_features_deventer.csv")
        chg = pd.read_csv(HERE / "work_sub/NOISE+SUB+ENV/cl_features_deventer.csv")
        ch = full.chainage_m.values
        P = pd.read_parquet(r"P:\11212716-011-et-ms-fusion\1.Deventer_railway_data\ps_model\points_clean.parquet",
                            columns=["chainage", "absdist", "trend_raw"])
        P = P[P.absdist <= 15]
        pc, pv = P.chainage.values, P.trend_raw.values
        sens = ("AHN4", "AHN6", "MLS", "Heli")
        chg_cols = [c for c in chg.columns if c.startswith(("ahn6_chg_", "heli_dzm_"))]
    else:
        full = pd.read_csv(HERE / "work_sub/ALL+SUB/cl_features_dronten.csv")
        chg = pd.read_csv(HERE / "work_sub/NOISE+SUB+ENV/cl_features_dronten.csv")
        ch = full.chainage_m.values
        P = pd.read_parquet(r"P:\11212716-011-et-ms-fusion\2.Dronten_railway_data\ps_model\points_features.parquet",
                            columns=["chainage_m", "within_15m", "mean_velocity"])
        P = P[P.within_15m.astype(bool)]
        pc, pv = P.chainage_m.values, P.mean_velocity.values
        sens = ("AHN4", "AHN5", "MLS")
        chg_cols = [c for c in chg.columns if c.startswith(("ahn5_chg_", "mls_chg_"))]
    assert (np.diff(ch) > 0).all()
    idx = np.clip(np.searchsorted((ch[:-1] + ch[1:]) / 2, pc), 0, len(ch) - 1)
    g = pd.DataFrame({"i": idx, "v": pv}).groupby("i").v.agg(["median", "size"])
    y = np.full(len(ch), np.nan)
    ok = g["size"] >= 3
    y[g.index[ok]] = g["median"][ok]
    env = [c for c in full.columns if c.startswith("env_")]
    sub = [c for c in full.columns if c.startswith("sub_")]
    sen = [c for c in full.columns if sensor_of(c) in sens]
    chg = chg[chg_cols].add_prefix("nz_")   # same names as raw heli columns in `full`, so keep them apart
    chg_cols = list(chg.columns)
    D = pd.concat([full[sen + env + sub], chg], axis=1)
    D["chainage_position"] = ch   # reference: location alone, no physical information
    sets = {"sensors (all)": sen, "change (noise-aware)": chg_cols, "environment": env, "subsurface": sub,
            "change + env + subsurface": chg_cols + env + sub, "everything": sen + chg_cols + env + sub,
            "position only (chainage)": ["chainage_position"]}
    sets = {k: v for k, v in sets.items() if v}
    return ch, y, D, sets, set(env + sub)


def smooth(X, w, static):
    X = X.fillna(X.median())
    if w <= 1:
        return X
    cols = [c for c in X if c not in static]
    X = X.copy()
    X[cols] = X[cols].rolling(w, center=True, min_periods=1).mean()
    return X


def folds(ch, w):
    blk = (ch // BLOCK_M).astype(int)
    fid = blk % NFOLD
    buf = max(100, 5 * w)
    for f in range(NFOLD):
        te = fid == f
        if not te.any():
            continue
        d = np.min(np.abs(ch[:, None] - ch[te][None, ::10]), axis=1)    # distance to the test sections
        yield ~te & (d > buf), te


def run(site):
    ch, y, D, sets, static = load(site)
    rows = []
    for w in WINDOWS:
        yw = pd.Series(y).rolling(w, center=True, min_periods=1).mean().values if w > 1 else y.copy()
        have = ~np.isnan(y)
        for name, cols in sets.items():
            X = smooth(D[cols], w, static).values
            Z = (X - X.mean(0)) / np.where(X.std(0) == 0, 1, X.std(0))
            for mname, mk in (("ridge", lambda: Ridge(alpha=3000.0)),
                              ("xgboost", lambda: XGBRegressor(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8,
                                                               colsample_bytree=0.5, min_child_weight=10, n_jobs=-1, random_state=0))):
                pred = np.full(len(y), np.nan)
                base = np.full(len(y), np.nan)
                for tr, te in folds(ch, w):
                    trm, tem = tr & have, te & have
                    if trm.sum() < 30 or tem.sum() < 5:
                        continue
                    m = mk().fit(Z[trm], yw[trm])
                    pred[tem] = m.predict(Z[tem]); base[tem] = yw[trm].mean()
                e = ~np.isnan(pred)
                r2 = 1 - np.sum((yw[e] - pred[e]) ** 2) / np.sum((yw[e] - base[e]) ** 2)
                rows.append(dict(site=site, window=w, features=name, model=mname, r2=r2,
                                 rho=spearmanr(yw[e], pred[e])[0], n=int(e.sum())))
                print(site, w, name, mname, f"R2 {r2:.3f}", flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(HERE / "work" / f"reg_cv_xgb_{site}{TAG}.csv", index=False)
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.5), sharey=True)
    for a, mname in zip(ax, ("ridge", "xgboost")):
        for name in sets:
            s = R[(R.model == mname) & (R.features == name)]
            a.plot([w * 5 for w in s.window], s.r2, "o-", label=name)
        a.axhline(0, color="k", lw=1)
        a.set_xscale("log"); a.set_xlabel("smoothing window (m)"); a.set_title(mname)
        a.grid(alpha=.3)
    ax[0].set_ylabel("R$^2$ on held-out blocks (0 = no better than the mean)")
    ax[1].legend(fontsize=9)
    fig.suptitle(f"{site.title()}: can the features predict the InSAR velocity of a section?", fontweight="bold", x=0.01, ha="left")
    fig.text(0.01, 0.005, f"Spatial block cross-validation: {BLOCK_M} m blocks held out, training sections within a buffer of the block removed. "
             "Target = median velocity of all satellite points in each 5 m section (smoothed with the same window as the features). "
             "Below 0 = worse than predicting the mean.", fontsize=9, color="#444", wrap=True)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    fig.savefig(OUT / f"reg_cv_xgb_{site}{TAG}.png", dpi=150)
    return R


if __name__ == "__main__":
    for s in (sys.argv[1:] or ["deventer", "dronten"]):
        R = run(s)
        print(R.pivot_table(index=["features", "model"], columns="window", values="r2").round(2).to_string())
