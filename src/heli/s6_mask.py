import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = r"P:\11212716-011-et-ms-fusion\1.Deventer_railway_data"
S = D + r"\new_pointclouds\sampled\\"
W = r"D:\et-ms-fusion\work\\"
O = r"D:\et-ms-fusion\outputs\\"
EP = {"2020-05": "HELI20200507_v12", "2024-03": "HELI20240321_v12", "2026-03": "HELI20260328_v12"}
ids = [f"DEV_{i:05d}" for i in range(1, 1315)]
sid = {s: i for i, s in enumerate(ids)}
mid = -7.375 + 0.25 * np.arange(60)
ma = np.abs(mid)
off = pd.read_csv(W + "heli_dz_sections.csv", index_col=0).reindex(ids)
ZSTD, ROUGH, PLAN, NMIN = 0.15, 0.04, 0.45, 5  # ZSTD applies to the p90-p10 range

Z, OK = {}, {}
for k, f in EP.items():
    p = pd.read_csv(S + f + "_profiles.csv.gz")
    i, j = p.section_id.map(sid).values, p.cross_bin.values
    def grid(c):
        a = np.full((len(ids), 60), np.nan); a[i, j] = p[c].values; return a
    z = grid("z_median") - off[f"offset_{k}_cm"].values[:, None] / 100
    ok = ((grid("z_p90") - grid("z_p10")) < ZSTD) & (grid("roughness_m_r050cm_median") < ROUGH) & (grid("planarity_r050cm_median") > PLAN) & (grid("n_points") >= NMIN)
    Z[k], OK[k] = z, ok
    print(k, "bins kept", round(np.nanmean(ok[:, ma > 5]), 3), "outer;", round(np.nanmean(ok[:, ma <= 5]), 3), "inner")

C = pd.DataFrame({"section_id": ids})
raw = pd.read_csv(W + "heli_changes.csv")
fig, ax = plt.subplots(2, 3, figsize=(17, 8))
for n, (a, b, tag) in enumerate((("2024-03", "2020-05", "2020_24"), ("2026-03", "2024-03", "2024_26"), ("2026-03", "2020-05", "2020_26"))):
    dz = (Z[a] - Z[b]) * 100
    dz[~(OK[a] & OK[b])] = np.nan
    dz[np.abs(dz) > 30] = np.nan
    for name, sel in (("crest", ma <= 2), ("mid", (ma > 2) & (ma <= 5)), ("outer", ma > 5)):
        sub = dz[:, sel]
        C[f"dzm_{tag}_{name}"] = np.nanmedian(sub, axis=1)
        C[f"dzm_{tag}_{name}_p90abs"] = np.nanpercentile(np.abs(sub), 90, axis=1)
        C[f"dzm_{tag}_{name}_frac"] = np.isfinite(sub).mean(axis=1)
    if n == 2:
        im = ax[0, 0].imshow(dz.T, aspect="auto", cmap="RdBu", vmin=-6, vmax=6, origin="lower", extent=[0, 6570, -7.5, 7.5])
        ax[0, 0].set_title("masked dz 2026-2020 (cm)"); plt.colorbar(im, ax=ax[0, 0])
        ax[0, 1].imshow(np.isfinite(dz).T, aspect="auto", cmap="gray", origin="lower", extent=[0, 6570, -7.5, 7.5]); ax[0, 1].set_title("kept bins")
        ax[0, 2].hist(raw[f"dz_{tag}_outer"].clip(-30, 30), 80, alpha=.5, label="before"); ax[0, 2].hist(C[f"dzm_{tag}_outer"], 80, alpha=.5, label="after")
        ax[0, 2].set_title("outer dz section median (cm)"); ax[0, 2].legend()
ch = pd.read_csv(W + "heli_dz_sections.csv", index_col=0).reindex(ids).chainage_m.values
for tag in ("2020_26",):
    for name in ("crest", "mid", "outer"):
        ax[1, 0].plot(ch, pd.Series(C[f"dzm_{tag}_{name}"]).rolling(5, center=True, min_periods=1).median(), lw=.8, label=name)
        ax[1, 1].plot(ch, C[f"dzm_{tag}_{name}_frac"], lw=.6, label=name)
ax[1, 0].set_ylim(-8, 8); ax[1, 0].legend(); ax[1, 0].set_title("masked dz 2020->26 by zone (cm)"); ax[1, 1].set_title("fraction of bins kept"); ax[1, 1].legend()
ax[1, 2].axis("off")
plt.tight_layout(); plt.savefig(O + "24_heli_dz_masked.png", dpi=100); plt.close()
C.insert(1, "chainage_m", ch)
C.to_csv(W + "heli_changes_masked.csv", index=False)
cols = [c for c in C if c.endswith(("_outer", "_mid", "_crest"))]
print("before outer p90abs 2020_26 median/p99:", raw.dz_2020_26_outer_p90abs.median().round(1), raw.dz_2020_26_outer_p90abs.quantile(.99).round(1))
print("after  outer p90abs 2020_26 median/p99:", C.dzm_2020_26_outer_p90abs.median().round(1), C.dzm_2020_26_outer_p90abs.quantile(.99).round(1))
print(C[cols].describe().loc[["count", "50%", "std", "min", "max"]].T.round(2).to_string())
