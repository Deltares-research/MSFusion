from pathlib import Path
import geopandas as gpd, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from shapely.ops import linemerge, substring
from geost.bro import BroApi
import geost

P = r"P:\11212716-011-et-ms-fusion\1.Deventer_railway_data\Deventer_ET_fusion.gpkg"
P = r"P:\11212716-011-et-ms-fusion\2.Dronten_railway_data\Dronten_ET_fusion.gpkg"
OUT = Path(__file__).resolve().parents[2] / "outputs"
OUT.mkdir(exist_ok=True)
DIST = 500
SEG = 500
TYPES = {"CPT": ("CPT", "tab:red", "^"), "BHR-GT": ("Geotechnical borehole (BHR-GT)", "tab:blue", "o"),
         "BHR-P": ("Pedological borehole (BHR-P)", "tab:green", "s"), "BHR-G": ("Geological borehole (BHR-G)", "tab:purple", "D")}

g = gpd.read_file(P).sort_values("chainage_m")
mid = gpd.GeoSeries(g.geometry.interpolate(0.5, normalized=True), crs=g.crs)
line = gpd.GeoSeries([__import__("shapely").LineString([(p.x, p.y) for p in mid])], crs=g.crs)
rail = line.iloc[0]
buf = line.buffer(DIST).iloc[0]
print("line length:", round(rail.length), "m")

results = {}
for t in TYPES:
    ids = set()
    n = int(rail.length // SEG) + 1
    for i in range(n):
        seg = substring(rail, i * SEG, min((i + 1) * SEG, rail.length)).buffer(DIST)
        api = BroApi()
        api.search_objects_in_bbox(*seg.bounds, epsg="28992", object_type=t)
        ids.update(api.object_list)
    print(t, "candidate ids in segment bboxes:", len(ids))
    if not ids:
        continue
    col = geost.bro_api_read(t, bro_ids=sorted(ids))
    h = col.header.copy()
    h = gpd.GeoDataFrame(h, geometry="geometry", crs=28992) if "geometry" in h else h
    h["dist_to_line_m"] = h.geometry.distance(rail)
    h = h[h.dist_to_line_m <= DIST]
    # chainage along the line for each object
    h["chainage_m"] = h.geometry.apply(rail.project)
    print(t, "within", DIST, "m:", len(h))
    results[t] = h
    h.drop(columns=[c for c in h.columns if h[c].map(lambda v: isinstance(v, (list, dict))).any()]).to_file(
        OUT / "bro_objects.gpkg", layer=t.replace("-", "_"), driver="GPKG")
line.to_file(OUT / "bro_objects.gpkg", layer="railway_line", driver="GPKG")

# Map
fig, ax = plt.subplots(figsize=(18, 9))
gpd.GeoSeries([buf], crs=28992).plot(ax=ax, color="khaki", alpha=0.4, label=f"{DIST} m corridor")
line.plot(ax=ax, color="black", lw=2, label="Railway")
for t, h in results.items():
    lab, c, m = TYPES[t]
    if len(h):
        h.plot(ax=ax, color=c, marker=m, markersize=28, edgecolor="k", linewidth=0.3, label=f"{lab} (n={len(h)})")
try:
    import contextily as cx
    cx.add_basemap(ax, crs=28992, source="https://service.pdok.nl/brt/achtergrondkaart/wmts/v2_0/standaard/EPSG:3857/{z}/{x}/{y}.png", attribution="Kaart: PDOK BRT")
except Exception as e:
    print("basemap skipped:", e)
ax.set_xlabel("RD x (m)"); ax.set_ylabel("RD y (m)")
ax.set_title(f"Deventer railway and BRO CPTs / boreholes within {DIST} m")
ax.legend(loc="upper left"); ax.set_aspect("equal")
plt.tight_layout(); plt.savefig(OUT / "08_bro_cpt_boreholes.png", dpi=130); plt.close()

# Counts along chainage
fig, ax = plt.subplots(figsize=(16, 3.5))
for t, h in results.items():
    lab, c, m = TYPES[t]
    ax.scatter(h.chainage_m, h.dist_to_line_m, c=c, marker=m, s=25, edgecolor="k", linewidth=0.3, label=lab)
ax.set_xlabel("chainage (m)"); ax.set_ylabel("distance to line (m)"); ax.legend(fontsize=7); ax.set_xlim(0, rail.length)
plt.tight_layout(); plt.savefig(OUT / "09_bro_along_chainage.png", dpi=110); plt.close()
for t, h in results.items():
    print(t, len(h), "| median dist:", round(h.dist_to_line_m.median(), 1), "| cols:", [c for c in h.columns][:12])
