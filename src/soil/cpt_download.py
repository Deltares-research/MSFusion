"""Download BRO CPTs within 200 m of each track (geost -> BRO API) and save as parquet (one row per depth step)."""
from pathlib import Path
import geost, pyogrio, geopandas as gpd
from shapely.geometry import LineString

OUT = Path(__file__).resolve().parents[2] / "cpt"; OUT.mkdir(exist_ok=True)
SITES = {"deventer": r"P:\11212716-011-et-ms-fusion\1.Deventer_railway_data\Deventer_ET_fusion.gpkg",
         "dronten": r"P:\11212716-011-et-ms-fusion\2.Dronten_railway_data\Dronten_ET_fusion.gpkg"}
for name, p in SITES.items():
    g = pyogrio.read_dataframe(p, columns=["chainage_m"]).sort_values("chainage_m")
    pts = [pt for geom in g.geometry for pt in geom.coords][::10]
    line = gpd.GeoDataFrame(geometry=[LineString([(a[0], a[1]) for a in pts])], crs=28992)
    cpt = geost.bro_api_read("CPT", geometry=line, buffer=200)
    print(name, type(cpt), len(cpt.header), list(cpt.data.columns))
    cpt.header.to_pickle(OUT / f"cpt_header_{name}.pkl")
    cpt.data.to_pickle(OUT / f"cpt_data_{name}.pkl")
