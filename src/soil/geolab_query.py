import os, sys
from pathlib import Path
import pandas as pd, geopandas as gpd, requests, urllib3
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from shapely.geometry import LineString, Point
from shapely.ops import substring

urllib3.disable_warnings()
HERE = Path(__file__).resolve().parents[2]
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)
BASE = "https://geolab.avi.directory.intra/api"
DIST, SEG =  2500, 500

token = next(l.split("=", 1)[1].strip().strip("\"'") for l in (HERE / ".env").read_text().splitlines()
             if l.startswith("TOKEN="))
H = {"Authorization": f"Bearer {token}"}

P = r"P:\11212716-011-et-ms-fusion\1.Deventer_railway_data\Deventer_ET_fusion.gpkg"
g = gpd.read_file(P).sort_values("chainage_m")
rail = LineString([(p.x, p.y) for p in g.geometry.interpolate(0.5, normalized=True)])

r = requests.get(f"{BASE}/Auth/validateAuth", headers=H, verify=False, timeout=60)
print("auth:", r.status_code)
if r.status_code != 200:
    sys.exit("token rejected")

rows = []
for i in range(int(rail.length // SEG) + 1):
    seg = substring(rail, i * SEG, min((i + 1) * SEG, rail.length))
    x0, y0, x1, y1 = seg.bounds
    params = {"BoundingBox.BufferRadius": DIST, "DateFrom": "1950-01-01", "IncludeConfidentialData": "true"}
    for k, (x, y) in enumerate([(x0, y0), (x1, y1)]):
        params[f"BoundingBox.CoordinatesCollection[{k}].xCoord"] = x
        params[f"BoundingBox.CoordinatesCollection[{k}].yCoord"] = y
    r = requests.get(f"{BASE}/GeoData", headers=H, params=params, verify=False, timeout=300)
    r.raise_for_status()
    rows += r.json()
print("raw records:", len(rows))
df = pd.json_normalize(rows)
if df.empty:
    sys.exit("no GeoLab records near the railway")
df = df.drop_duplicates(subset=[c for c in ("experimentId", "experimentFile.fileName") if c in df])
df = df.dropna(subset=["locationXCoordinate", "locationYCoordinate"])
df["geometry"] = [Point(x, y) for x, y in zip(df.locationXCoordinate, df.locationYCoordinate)]
gdf = gpd.GeoDataFrame(df.drop(columns=["keywords"], errors="ignore"), geometry="geometry", crs=28992)
gdf["dist_to_line_m"] = gdf.geometry.distance(rail)
gdf["chainage_m"] = gdf.geometry.apply(rail.project)
gdf = gdf[gdf.dist_to_line_m <= DIST]
gdf.to_file(OUT / f"geolab_within_{DIST}m.gpkg", layer="geolab", driver="GPKG")
gdf.drop(columns="geometry").to_csv(OUT / f"geolab_within_{DIST}m.csv", index=False)

exp = gdf.drop_duplicates("experimentId")
print(f"\nexperiments within {DIST} m:", len(exp), "| projects:", exp.projectNumber.nunique())
print(exp.groupby(["experimentType"], dropna=False).size().to_string())
print(exp.groupby(["projectNumber", "projectTitle"]).size().to_string())
print(exp.soilType.value_counts(dropna=False).to_string())

fig, ax = plt.subplots(figsize=(18, 9))
gpd.GeoSeries([rail.buffer(DIST)], crs=28992).plot(ax=ax, color="khaki", alpha=0.4)
gpd.GeoSeries([rail], crs=28992).plot(ax=ax, color="black", lw=2)
for t, d in exp.groupby("experimentType", dropna=False):
    d.plot(ax=ax, markersize=35, edgecolor="k", linewidth=0.3, label=f"{t} (n={len(d)})")
try:
    import contextily as cx
    cx.add_basemap(ax, crs=28992, source="https://service.pdok.nl/brt/achtergrondkaart/wmts/v2_0/standaard/EPSG:3857/{z}/{x}/{y}.png", attribution="Kaart: PDOK BRT")
except Exception as e:
    print("basemap skipped:", e)
ax.set_aspect("equal"); ax.legend(loc="upper left"); ax.set_title(f"GeoLab experiments within {DIST} m of the railway")
plt.tight_layout(); plt.savefig(OUT / "10_geolab_experiments.png", dpi=130)
