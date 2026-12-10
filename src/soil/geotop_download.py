"""Download GeoTOP (via geost, OPeNDAP) around the Deventer and Dronten tracks and save as netcdf."""
from pathlib import Path
import geost, pyogrio
from geost.bro import GeoTop

OUT = Path(__file__).resolve().parents[2] / "geotop"; OUT.mkdir(exist_ok=True)
SITES = {"deventer": r"P:\11212716-011-et-ms-fusion\1.Deventer_railway_data\Deventer_ET_fusion.gpkg",
         "dronten": r"P:\11212716-011-et-ms-fusion\2.Dronten_railway_data\Dronten_ET_fusion.gpkg"}
BUF = 500
for name, p in SITES.items():
    x0, y0, x1, y1 = pyogrio.read_dataframe(p, columns=["section_id"]).total_bounds
    bbox = (x0 - BUF, y0 - BUF, x1 + BUF, y1 + BUF)
    gt = GeoTop.from_opendap(bbox=bbox, lazy=False)
    print(name, bbox, gt.ds.sizes, list(gt.ds.data_vars), "z", float(gt.ds.z.min()), float(gt.ds.z.max()))
    gt.ds.to_netcdf(OUT / f"geotop_{name}.nc")
