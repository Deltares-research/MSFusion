"""Step 2+4: clean displacement target, common-mode removal, parametric temporal basis, noise ceiling."""
import glob
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

O = Path(r"P:\11212716-011-et-ms-fusion\1.Deventer_railway_data\ps_model")
FIG = Path(__file__).parent / "outputs"
COH_MIN, DMAX = 0.6, 30.0
BINS = [0, 2, 5, 7.5, 15, 30]
tags = sorted(p.stem[5:] for p in O.glob("meta_*.parquet"))


def design(t_yr):
    t = t_yr - t_yr.mean()
    return np.c_[np.ones_like(t), t, 0.5 * t ** 2, np.cos(2 * np.pi * t_yr), np.sin(2 * np.pi * t_yr)]  # offset, trend, accel, annual


def fit(ts, t_yr):
    A = design(t_yr)
    coef, *_ = np.linalg.lstsq(A, ts.T, rcond=None)
    res = ts.T - A @ coef
    return coef.T, res.std(0)


rows, summ = [], []
clean = {}
for tag in tags:
    m = pd.read_parquet(O / f"meta_{tag}.parquet")
    z = np.load(O / f"ts_{tag}.npz")
    ts = z["ts"].astype(np.float64)
    dates = pd.to_datetime(z["dates"], format="%Y%m%d")
    t_yr = (dates - pd.Timestamp("2000-01-01")).days.values / 365.25

    vert = ts / m.los_up.values[:, None]  # LOS -> vertical assuming purely vertical motion
    far = ((m.absdist > 30) & (m.coh >= 0.7)).values
    cm = np.median(vert[far], axis=0)  # regional common-mode (atmosphere/orbit/reference)
    cm_los = np.median(ts[far], axis=0)
    sel = ((m.absdist <= DMAX) & (m.coh >= COH_MIN)).values
    d_los = ts[sel] - cm_los
    d_vert = vert[sel] - cm
    coef, sd = fit(d_vert, t_yr)
    coef_raw, sd_raw = fit(vert[sel], t_yr)
    mm = m[sel].reset_index(drop=True)
    mm["trend"], mm["accel"], mm["ann_cos"], mm["ann_sin"] = coef[:, 1], coef[:, 2], coef[:, 3], coef[:, 4]
    mm["ann_amp"] = np.hypot(coef[:, 3], coef[:, 4])
    mm["resid_sd"] = sd
    mm["trend_raw"] = coef_raw[:, 1]
    mm["dataset"] = tag
    # standard error of the trend from the residual noise (white-noise approx.)
    tc = t_yr - t_yr.mean()
    mm["trend_se"] = sd / np.sqrt((tc ** 2).sum())
    rows.append(mm)
    clean[tag] = dict(ts=d_vert.astype(np.float32), t_yr=t_yr, cm=cm, vert_raw=vert[sel])
    np.savez_compressed(O / f"clean_{tag}.npz", ts_vert=d_vert.astype(np.float32), ts_los=d_los.astype(np.float32),
                        t_yr=t_yr, common_mode=cm, sel=np.where(sel)[0])
    summ.append(dict(dataset=tag, n_pts=int(sel.sum()), n_far_ref=int(far.sum()),
                     sd_before=float(np.std(vert[sel])), sd_after=float(np.std(d_vert)),
                     resid_sd_med=float(np.median(sd)), trend_med=float(np.median(coef[:, 1])),
                     trend_sd=float(coef[:, 1].std()), trend_se_med=float(mm.trend_se.median())))

PT = pd.concat(rows, ignore_index=True)
PT.to_parquet(O / "points_clean.parquet")
S = pd.DataFrame(summ)
print(S.round(2).to_string())

# ---- noise ceiling: same pid measured in 2019-23 and 2020-24, trend refit on the overlapping window
ceil = []
for tr in sorted({t[:12] for t in tags}):
    a, b = f"{tr}_2019_2023", f"{tr}_2020_2024"
    ia = PT[PT.dataset == a].reset_index(drop=True)
    ib = PT[PT.dataset == b].reset_index(drop=True)
    com = sorted(set(ia.pid) & set(ib.pid))
    ia_i = {p: i for i, p in enumerate(ia.pid)}
    ib_i = {p: i for i, p in enumerate(ib.pid)}
    out = {}
    for nm, tg in ((a, ia_i), (b, ib_i)):
        c = clean[nm]
        win = (c["t_yr"] >= 2020.0 - 2000 + 0.0) & (c["t_yr"] <= 2023.95 - 2000 + 0.0)
        idx = np.array([tg[p] for p in com])
        co, _ = fit(c["ts"][idx][:, win].astype(np.float64), c["t_yr"][win])
        out[nm] = co
    for j, nm in ((1, "trend"), (2, "accel"), (3, "ann_cos"), (4, "ann_sin")):
        r = np.corrcoef(out[a][:, j], out[b][:, j])[0, 1]
        ceil.append(dict(track=tr, param=nm, n_common=len(com), r_between_periods=r,
                         sd_a=out[a][:, j].std(), sd_b=out[b][:, j].std()))
    if tr == "015_0310_IW1":
        keep_scatter = (out[a][:, 1], out[b][:, 1])
C = pd.DataFrame(ceil)
print(C.round(2).to_string())
S.to_csv(Path(__file__).parent / "work" / "ps_clean_summary.csv", index=False)
C.to_csv(Path(__file__).parent / "work" / "ps_noise_ceiling.csv", index=False)

# ---- figures
fig, ax = plt.subplots(2, 3, figsize=(20, 10))
tag = "037_0763_IW2_2020_2024"
c = clean[tag]; m = PT[PT.dataset == tag].reset_index(drop=True)
t = c["t_yr"] + 2000
raw_cm = c["vert_raw"]
near = np.argsort(m.absdist.values)[:1].tolist() + np.argsort(np.abs(m.absdist.values - 12))[:1].tolist()
for k, i in enumerate(near):
    a = ax[0, k]
    a.plot(t, raw_cm[i], color="grey", lw=0.8, label="vertical (raw)")
    a.plot(t, c["ts"][i], color="navy", lw=0.9, label="common-mode removed")
    A = design(c["t_yr"]); co, _ = fit(c["ts"][i][None].astype(float), c["t_yr"])
    a.plot(t, A @ co[0], color="crimson", lw=2, label="trend+accel+annual fit")
    a.set_title(f"{tag}: point {m.pid[i]}, distance {m.absdist[i]:.1f} m, coh {m.coh[i]:.2f}", fontsize=9)
    a.set_ylabel("mm"); a.legend(fontsize=7)
ax[0, 2].plot(t, c["cm"], color="teal"); ax[0, 2].set_title("common-mode (median of far points) removed", fontsize=9)
ax[0, 2].set_ylabel("mm")
ax[1, 0].scatter(*keep_scatter, s=6, alpha=0.5)
lim = np.percentile(np.r_[keep_scatter], [1, 99])
ax[1, 0].plot(lim, lim, "k--", lw=0.8)
r1 = C[(C.track == "015_0310_IW1") & (C.param == "trend")].r_between_periods.iloc[0]
ax[1, 0].set_title(f"015_0310: trend of same PS in two periods (2020-23 window), r={r1:.2f}", fontsize=9)
ax[1, 0].set_xlabel("trend, 2019-23 file (mm/yr)"); ax[1, 0].set_ylabel("trend, 2020-24 file (mm/yr)")
PT["bin"] = pd.cut(PT.absdist, BINS)
PT.boxplot(column="resid_sd", by="bin", ax=ax[1, 1], showfliers=False); ax[1, 1].set_title("residual noise (mm) by distance to track", fontsize=9)
PT.boxplot(column="trend", by="bin", ax=ax[1, 2], showfliers=False); ax[1, 2].set_title("fitted vertical trend (mm/yr) by distance to track", fontsize=9)
plt.suptitle("")
plt.tight_layout(); plt.savefig(FIG / "34_ps_clean_examples.png", dpi=100); plt.close()

fig, ax = plt.subplots(1, 2, figsize=(18, 5.5))
for nm, a in zip(("trend", "ann_amp"), ax):
    for tg, g in PT.groupby("dataset"):
        a.scatter(g.chainage, g[nm], s=3, alpha=0.4, label=tg)
    a.set_xlabel("chainage (m)"); a.set_ylabel(nm + (" (mm/yr)" if nm == "trend" else " (mm)"))
ax[0].legend(fontsize=6, markerscale=3)
plt.tight_layout(); plt.savefig(FIG / "35_ps_trend_chainage.png", dpi=100); plt.close()
