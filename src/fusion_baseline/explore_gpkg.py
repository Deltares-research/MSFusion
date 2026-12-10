import re
from pathlib import Path
import numpy as np, pandas as pd, geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

P = r"P:\11212716-011-et-ms-fusion\1.Deventer_railway_data\Deventer_ET_fusion.gpkg"
P = r"P:\11212716-011-et-ms-fusion\2.Dronten_railway_data\Dronten_ET_fusion.gpkg"
OUT = Path(__file__).resolve().parents[2] / "outputs"
OUT.mkdir(exist_ok=True)
g = gpd.read_file(P)

tracks = sorted({re.match(r"insar_(\d+_\d+_IW\d_VV)", c).group(1) for c in g if c.startswith("insar_")})
for per in ["2019_2023", "2020_2024"]:
    vel = [f"insar_{t}_{per}_velocity_median" for t in tracks]
    npt = [f"insar_{t}_{per}_n_points" for t in tracks]
    g[f"insar_{per}_vel_mean_tracks"] = g[vel].mean(axis=1)
    g[f"insar_{per}_n_points_total"] = g[npt].sum(axis=1)

# 1. Overview
fig, ax = plt.subplots(figsize=(12, 9))
g.plot(column="chainage_m", cmap="viridis", ax=ax, legend=True, lw=1.5, legend_kwds={"label": "chainage (m)"})
ax.set_title("Cross-sections coloured by chainage"); ax.set_xlabel("RD x (m)"); ax.set_ylabel("RD y (m)")
plt.tight_layout(); plt.savefig(OUT / "01_overview.png", dpi=120); plt.close()

# 2. Attribute maps
panels = [
    ("ahn4_z_median", "AHN4 z median (m)", "terrain"), #("ahn6_z_median", "AHN6 z median (m)", "terrain"),
    ("mls_z_median", "MLS z median (m)", "terrain"), ("env_glg_center", "GLG depth (centre)", "Blues"),
    ("env_soil_5m_dominant", "Soil 5 m dominant", "tab20"), ("env_soil_12m_dominant", "Soil 12 m dominant", "tab20"),
    ("insar_2019_2023_vel_mean_tracks", "InSAR LOS vel 2019-23 (track mean)", "RdBu"),
    ("insar_2020_2024_vel_mean_tracks", "InSAR LOS vel 2020-24 (track mean)", "RdBu"),
    ("ahn4_n_points", "AHN4 n points", "magma"),# ("ahn6_n_points", "AHN6 n points", "magma"),
    ("mls_n_points", "MLS n points", "magma"), ("insar_2019_2023_n_points_total", "InSAR n points 2019-23", "magma"),
]
fig, axes = plt.subplots(3, 4, figsize=(30, 15), gridspec_kw={"height_ratios": [0.7, 0.7, 1]})
for a, (col, title, cm) in zip(axes.ravel(), panels):
    if cm == "magma":
        v = g[col].dropna()
        a.hist(v, bins=40, color="#8c2d7e", edgecolor="white")
        a.set_title(title + f" (median {v.median():.0f}, n={len(v)})", fontsize=10)
        a.set_xlabel("points per section"); a.set_ylabel("sections"); a.tick_params(labelsize=7)
        continue
    kw = {}
    if "vel" in col:
        m = g[col].abs().quantile(0.98); kw = dict(vmin=-m, vmax=m)
    g.plot(column=col, cmap=cm, ax=a, lw=1.2, legend=True, missing_kwds={"color": "lightgrey"}, **kw)
    a.set_title(title, fontsize=10)
    a.tick_params(labelsize=6)
plt.tight_layout(h_pad=0.8, w_pad=1.5); plt.savefig(OUT / "02_attribute_maps.png", dpi=100); plt.close()

# 3. Along-chainage profiles
rows = [
    ("z median (m)", ["ahn4_z_median", "mls_z_median"]),
    ("n points", ["ahn4_n_points", "mls_n_points"]),
    ("roughness r0.5", ["ahn4_roughness_m_r050cm_median", "mls_roughness_m_r050cm_median"]), # , "ahn6_roughness_m_r050cm_median"
    ("planarity r0.5", ["ahn4_planarity_r050cm_median", "mls_planarity_r050cm_median"]), # , "ahn6_planarity_r050cm_median"
    ("GLG min/max", ["env_glg_min", "env_glg_max"]),
    ("soil dominant", ["env_soil_5m_dominant", "env_soil_12m_dominant"]),
    ("InSAR vel median 2019-23", [f"insar_{t}_2019_2023_velocity_median" for t in tracks]),
    ("InSAR n points", ["insar_2019_2023_n_points_total", "insar_2020_2024_n_points_total"]),
]
fig, axes = plt.subplots(len(rows), 1, figsize=(18, 2.6 * len(rows)), sharex=True)
for a, (t, cols) in zip(axes, rows):
    for c in cols:
        a.plot(g.chainage_m, g[c], lw=0.8, label=c.replace("insar_", "")[:30],
               drawstyle="steps-mid" if "soil" in c else "default")
    a.set_ylabel(t, fontsize=8); a.legend(fontsize=6, ncol=4, loc="upper right")
axes[-1].set_xlabel("chainage (m)")
plt.tight_layout(); plt.savefig(OUT / "03_chainage_profiles.png", dpi=90); plt.close()

# 4. Missingness
nocol = ("red_median", "green_median", "blue_median", "source")
groups = {
    "AHN4 any NaN": [c for c in g if c.startswith("ahn4_") and not c.endswith(nocol)],
    #"AHN6 any NaN": [c for c in g if c.startswith("ahn6_") and not c.endswith(nocol)],
    "MLS any NaN": [c for c in g if c.startswith("mls_") and not c.endswith(nocol)],
    "GLG NaN": ["env_glg_min"],
}
for per in ["2019_2023", "2020_2024"]:
    for t in tracks:
        groups[f"InSAR {t} {per}"] = [f"insar_{t}_{per}_velocity_median"]
M = pd.DataFrame({k: g[v].isna().any(axis=1) for k, v in groups.items()}).astype(int)
fig, ax = plt.subplots(figsize=(18, 5))
sns.heatmap(M.T, cmap="Reds", cbar=False, ax=ax, xticklabels=False)
ax.set_xlabel("cross-section index (5 m steps)"); ax.set_title("Missing data along the railway (red = missing)")
plt.tight_layout(); plt.savefig(OUT / "04_missingness.png", dpi=100); plt.close()

# 5. Cross-source agreement
pairs = [("ahn4_z_median", "ahn6_z_median"), ("ahn4_z_median", "mls_z_median"), #("ahn6_z_median", "mls_z_median"),
         ("ahn4_roughness_m_r050cm_median", "mls_roughness_m_r050cm_median"), #"ahn6_roughness_m_r050cm_median"),
         #("ahn6_roughness_m_r050cm_median", "mls_roughness_m_r050cm_median"),
         #("ahn4_planarity_r050cm_median", "ahn6_planarity_r050cm_median"),
         #("ahn6_planarity_r050cm_median", "mls_planarity_r050cm_median"),
         ("insar_2019_2023_vel_mean_tracks", "insar_2020_2024_vel_mean_tracks")]
fig, axes = plt.subplots(2, 4, figsize=(20, 9))
for a, (x, y) in zip(axes.ravel(), pairs):
    d = g[[x, y]].dropna()
    a.scatter(d[x], d[y], s=4, alpha=0.5)
    a.set_xlabel(x, fontsize=7); a.set_ylabel(y, fontsize=7)
    a.set_title(f"Spearman={d.corr('spearman').iloc[0,1]:.2f} n={len(d)}", fontsize=9)
plt.tight_layout(); plt.savefig(OUT / "05_cross_source_scatter.png", dpi=90); plt.close()

# 6. Correlations
feat = ("z_median", "z_std", "intensity_median", "roughness_m_r050cm_median", "signed_plane_residual_m_r050cm_median",
        "verticality_r050cm_median", "planarity_r050cm_median", "linearity_r050cm_median", "surface_variation_r050cm_median")
key = (["chainage_m", "env_glg_center", "env_glg_range", "env_soil_5m_dominant", "env_soil_12m_dominant"]
       + [f"{s}_{f}" for s in ("ahn4", "mls") for f in feat] # , "ahn6"
       + ["insar_2019_2023_vel_mean_tracks", "insar_2020_2024_vel_mean_tracks", "insar_2019_2023_n_points_total"])
C = g[key].corr("spearman")
C.to_csv(OUT / "spearman_key_features.csv")
fig, ax = plt.subplots(figsize=(16, 14))
sns.heatmap(C, cmap="RdBu_r", vmin=-1, vmax=1, center=0, ax=ax, square=True, cbar_kws={"shrink": .6})
ax.tick_params(labelsize=7)
plt.tight_layout(); plt.savefig(OUT / "06_correlation_key.png", dpi=100); plt.close()

# 7. Autocorrelation along chainage
cols = [ "mls_z_median","mls_roughness_m_r050cm_median", # "ahn6_z_median",  "ahn6_roughness_m_r050cm_median",
        "env_glg_center", "insar_2019_2023_vel_mean_tracks"]
fig, ax = plt.subplots(figsize=(9, 5))
for c in cols:
    ax.plot(np.arange(1, 41) * 5, [g[c].autocorr(l) for l in range(1, 41)], label=c)
ax.set_xlabel("lag (m)"); ax.set_ylabel("autocorrelation"); ax.legend(fontsize=7); ax.grid(alpha=.3)
plt.tight_layout(); plt.savefig(OUT / "07_autocorrelation.png", dpi=100); plt.close()

# Text summary
pd.set_option("display.width", 250)
print("Chainage:", g.chainage_m.min(), "-", g.chainage_m.max(), "| step:", g.chainage_m.diff().median(),
      "| line length:", round(g.geometry.length.median(), 2))
print("Sources:", {s: g[f"{s}_source"].unique().tolist() for s in ("ahn4", "mls")}) 
print("Soil 5m:", g.env_soil_5m_dominant.value_counts().to_dict())
print("Soil 12m:", g.env_soil_12m_dominant.value_counts().to_dict())
print("Heterogeneous 5m/12m:", int(g.env_soil_5m_heterogeneous.sum()), int(g.env_soil_12m_heterogeneous.sum()))
print("Unique GLG centre:", g.env_glg_center.nunique(), "| soil5 change points:", int((g.env_soil_5m_dominant.diff() != 0).sum()))
print("Missing (sections):", M.sum().to_dict())
print(g[[c for c in key if c != "chainage_m"]].describe().T[["count", "mean", "std", "min", "50%", "max"]].round(3).to_string())
tri = C.where(np.triu(np.ones(C.shape), 1).astype(bool)).stack().rename("rho").reset_index()
tri["abs"] = tri.rho.abs()
tri["a"] = tri.level_0.str.split("_").str[0]; tri["b"] = tri.level_1.str.split("_").str[0]
print("\nTop cross-source correlations:")
print(tri[tri.a != tri.b].sort_values("abs", ascending=False).head(15)[["level_0", "level_1", "rho"]].round(2).to_string(index=False))
print("\nInSAR correlations:")
ins = tri[tri.level_0.str.startswith("insar") | tri.level_1.str.startswith("insar")]
print(ins.sort_values("abs", ascending=False).head(10)[["level_0", "level_1", "rho"]].round(2).to_string(index=False))
