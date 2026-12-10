import re
from pathlib import Path
import geopandas as gpd
import matplotlib.pyplot as plt

P = r"P:\11212716-011-et-ms-fusion\1.Deventer_railway_data\Deventer_ET_fusion.gpkg"
OUT = Path(__file__).resolve().parents[2] / "outputs"
g = gpd.read_file(P)
tracks = sorted({re.match(r"insar_(\d+_\d+_IW\d_VV)", c).group(1) for c in g if c.startswith("insar_")})
pers = ["2019_2023", "2020_2024"]

# A: period vs period per track
fig, axes = plt.subplots(1, len(tracks), figsize=(5 * len(tracks), 5))
for a, t in zip(axes, tracks):
    x, y = (f"insar_{t}_{p}_velocity_median" for p in pers)
    d = g[[x, y]].dropna()
    a.scatter(d[x], d[y], s=6, alpha=0.5)
    lim = [min(d.min()), max(d.max())]
    a.plot(lim, lim, "k--", lw=0.8)
    a.set_xlabel("2019-23 velocity (mm/yr)"); a.set_ylabel("2020-24 velocity (mm/yr)")
    a.set_title(f"{t}\nSpearman={d.corr('spearman').iloc[0,1]:.2f} n={len(d)}", fontsize=9)
plt.tight_layout(); plt.savefig(OUT / "25_insar_period_vs_period.png", dpi=100); plt.close()

# B: each InSAR source vs key point-cloud / env features
feats = ["chainage_m", "ahn6_z_median", "ahn6_roughness_m_r050cm_median", "mls_roughness_m_r050cm_median",
         "mls_planarity_r050cm_median", "env_glg_center"]
feats = [f for f in feats if f in g]
srcs = [(t, p) for p in pers for t in tracks]
fig, axes = plt.subplots(len(srcs), len(feats), figsize=(3.4 * len(feats), 2.6 * len(srcs)))
for i, (t, p) in enumerate(srcs):
    y = f"insar_{t}_{p}_velocity_median"
    for j, f in enumerate(feats):
        a = axes[i, j]
        d = g[[f, y]].dropna()
        a.scatter(d[f], d[y], s=3, alpha=0.4)
        a.set_title(f"rho={d.corr('spearman').iloc[0,1]:.2f} n={len(d)}", fontsize=7)
        a.tick_params(labelsize=6)
        if i == len(srcs) - 1:
            a.set_xlabel(f, fontsize=7)
        if j == 0:
            a.set_ylabel(f"{t}\n{p}", fontsize=6)
plt.tight_layout(); plt.savefig(OUT / "26_insar_sources_vs_features.png", dpi=90); plt.close()
print(tracks)
