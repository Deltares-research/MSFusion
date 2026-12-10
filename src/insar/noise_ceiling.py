"""Noise ceiling for PS trend at section scale: how much variance is reproducible?

Per site: (a) 1 - E[se^2]/var(trend) per source, (b) split-half reliability of 25 m chainage-bin means within a source
(Spearman-Brown corrected), (c) correlation of 25 m bin means between different tracks of the same period.
Prints a table and saves outputs/noise_ceiling_<site>.png and outputs/noise_ceiling.csv.
"""
from pathlib import Path
import itertools
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parents[2] / "outputs"
PS = {"deventer": (r"P:\11212716-011-et-ms-fusion\1.Deventer_railway_data\ps_model\points_features.parquet", "trend_se"),
      "dronten": (r"P:\11212716-011-et-ms-fusion\2.Dronten_railway_data\ps_model\points_features.parquet", "mean_velocity_std")}
BIN = 25.0
rng = np.random.default_rng(14)
rows = []
for site, (path, se_col) in PS.items():
    cols = ["track", "period", "chainage", "trend"] + ([se_col] if se_col else [])
    d = pd.read_parquet(path, columns=cols)
    d["source"] = d["track"] + "_" + d["period"]
    d["bin"] = (d["chainage"] // BIN).astype(int)
    bm = {}
    for src, g in d.groupby("source"):
        var = g["trend"].var()
        se_ceiling = 1 - (g[se_col] ** 2).mean() / var if se_col in g else np.nan
        # split-half within 25 m bins
        a, b = [], []
        for _, gg in g.groupby("bin"):
            if len(gg) >= 2:
                idx = rng.permutation(len(gg))
                h = len(gg) // 2
                a.append(gg["trend"].to_numpy()[idx[:h]].mean())
                b.append(gg["trend"].to_numpy()[idx[h:2 * h]].mean())
        r = np.corrcoef(a, b)[0, 1] if len(a) > 10 else np.nan
        rows.append(dict(site=site, source=src, n_points=len(g), trend_var=var, se_ceiling_R2=se_ceiling,
                         split_half_r=r, split_half_reliability=2 * r / (1 + r) if r == r else np.nan))
        bm[src] = g.groupby("bin")["trend"].mean()
    pair = []
    for period in d["period"].unique():
        srcs = [s for s in bm if s.endswith(period)]
        for s1, s2 in itertools.combinations(srcs, 2):
            j = pd.concat([bm[s1], bm[s2]], axis=1, join="inner").dropna()
            if len(j) > 10:
                pair.append(dict(site=site, period=period, a=s1, b=s2, n_bins=len(j), r=np.corrcoef(j.iloc[:, 0], j.iloc[:, 1])[0, 1]))
    pr = pd.DataFrame(pair)
    print(f"\n== {site}: mean inter-track r of {BIN:.0f} m bin means = {pr.r.mean():.2f} (n pairs {len(pr)})")
    fig, ax = plt.subplots(1, 3, figsize=(18, 5))
    s = pd.DataFrame([r for r in rows if r["site"] == site])
    ax[0].bar(range(len(s)), s["se_ceiling_R2"]); ax[0].set_title("1 - E[se^2]/var(trend)  (point-level noise ceiling)")
    ax[1].bar(range(len(s)), s["split_half_reliability"]); ax[1].set_title(f"split-half reliability of {BIN:.0f} m bin means")
    ax[2].bar(range(len(pr)), pr["r"]); ax[2].set_title("inter-track r of bin means (same period)")
    for a_, lab in zip(ax[:2], [s["source"]] * 2):
        a_.set_xticks(range(len(s))); a_.set_xticklabels(lab, rotation=75, ha="right", fontsize=6)
    ax[2].set_xticks(range(len(pr))); ax[2].set_xticklabels(pr["a"].str[:8] + "/" + pr["b"].str[:8] + " " + pr["period"].str[:4], rotation=75, ha="right", fontsize=6)
    fig.suptitle(site); fig.tight_layout(); fig.savefig(OUT / f"noise_ceiling_{site}.png", dpi=110); plt.close(fig)
    print(s[["source", "n_points", "trend_var", "se_ceiling_R2", "split_half_reliability"]].round(3).to_string(index=False))
pd.DataFrame(rows).to_csv(OUT / "noise_ceiling.csv", index=False)
