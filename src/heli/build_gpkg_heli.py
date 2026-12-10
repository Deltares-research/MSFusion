import pandas as pd, numpy as np, geopandas as gpd

D = r"P:\11212716-011-et-ms-fusion\1.Deventer_railway_data"
S = D + r"\new_pointclouds\sampled\\"
E = {"heli2020": "HELI20200507_v12", "heli2024": "HELI20240321_v12", "heli2026": "HELI20260328_v12"}

g = gpd.read_file(D + r"\Deventer_ET_fusion.gpkg")
n0 = g.shape[1]
dz = pd.read_csv(r"D:\et-ms-fusion\work\heli_dz_sections.csv").set_index("index" if "index" in pd.read_csv(r"D:\et-ms-fusion\work\heli_dz_sections.csv", nrows=1).columns else "section_id") \
    if False else pd.read_csv(r"D:\et-ms-fusion\work\heli_dz_sections.csv", index_col=0)
dz.index.name = "section_id"
g = g.set_index("section_id")
add = []
for pre, f in E.items():
    s = pd.read_csv(S + f + "_sections.csv").set_index("section_id").drop(columns=["source", "chainage_m", "s_start_m", "s_end_m"])
    s.columns = [f"{pre}_{c}" for c in s.columns]
    add.append(s)
H = pd.concat(add, axis=1)
for pre, k in [("heli2020", "2020-05"), ("heli2024", "2024-03"), ("heli2026", "2026-03")]:
    H[f"{pre}_z_offset_cm"] = dz[f"offset_{k}_cm"]
    H[f"{pre}_z_median_corr"] = H[f"{pre}_z_median"] - dz[f"offset_{k}_cm"] / 100
for c in ["2024-03-2020-05", "2026-03-2024-03", "2026-03-2020-05"]:
    a, b = c.split("-")[0:2], None
H["heli_dz_2020_2024_crest_cm"] = dz["2024-03-2020-05"]
H["heli_dz_2024_2026_crest_cm"] = dz["2026-03-2024-03"]
H["heli_dz_2020_2026_crest_cm"] = dz["2026-03-2020-05"]
H["heli_d_rough_r050_2020_2026"] = H.heli2026_roughness_m_r050cm_median - H.heli2020_roughness_m_r050cm_median
out = g.join(H).reset_index()
out = gpd.GeoDataFrame(out, geometry="geometry", crs=g.crs)
dst = D + r"\Deventer_ET_fusion_heli.gpkg"
out.to_file(dst, layer="cross_sections", driver="GPKG")
print(out.shape, "orig cols", n0, "added", out.shape[1] - n0)
chk = gpd.read_file(dst)
print(chk.shape, chk.crs.to_epsg(), chk[["heli_dz_2020_2026_crest_cm", "heli2026_n_points"]].notna().sum().to_dict())
