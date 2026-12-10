"""Step 1: EGMS points -> track geometry (chainage, signed cross-track, distance) + point->section link table."""
import re, glob
from pathlib import Path
import numpy as np, pandas as pd, geopandas as gpd
from pyproj import Transformer
from scipy.spatial import cKDTree

GPKG = r"P:\11212716-011-et-ms-fusion\1.Deventer_railway_data\Deventer_ET_fusion.gpkg"
EGMS = r"P:\11212716-011-et-ms-fusion\Railway_case\EGMS_cropped\deventer"
OUT = Path(r"P:\11212716-011-et-ms-fusion\1.Deventer_railway_data\ps_model")
OUT.mkdir(exist_ok=True)
MAXD = 150.0   # keep far points too (used for common-mode estimate); the model uses <= 30 m
K = 6          # sections linked per point

g = gpd.read_file(GPKG).sort_values("chainage_m").reset_index(drop=True)
mid = np.array([[l.interpolate(0.5, normalized=True).x, l.interpolate(0.5, normalized=True).y] for l in g.geometry])
ch_s = g.chainage_m.values
tang = np.gradient(mid, axis=0)
tang /= np.linalg.norm(tang, axis=1, keepdims=True)
norm = np.c_[-tang[:, 1], tang[:, 0]]  # left normal

# dense centreline (0.5 m) with chainage and local frame
seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(mid, axis=0), axis=1))]
dense_s = np.arange(seg[0], seg[-1], 0.5)
dense = np.c_[np.interp(dense_s, seg, mid[:, 0]), np.interp(dense_s, seg, mid[:, 1])]
dense_ch = np.interp(dense_s, seg, ch_s)
dt = np.c_[np.interp(dense_s, seg, tang[:, 0]), np.interp(dense_s, seg, tang[:, 1])]
dt /= np.linalg.norm(dt, axis=1, keepdims=True)
dtree = cKDTree(dense)
stree = cKDTree(mid)
tr = Transformer.from_crs(4326, 28992, always_xy=True)

meta_all, links_all = [], []
for f in sorted(glob.glob(EGMS + r"\EGMS_L2b_*_1.csv")):
    m = re.search(r"L2b_(\d+_\d+_IW\d)_VV_(\d{4}_\d{4})", f)
    track, per = m.group(1), m.group(2)
    df = pd.read_csv(f).rename(columns={"height_ortho": "height", "rmse_ts": "rmse"})
    dates = [c for c in df.columns if c[:2] == "20" and c.isdigit()]
    x, y = tr.transform(df.longitude.values, df.latitude.values)
    P = np.c_[x, y]
    d, i = dtree.query(P)
    keep = d <= MAXD
    df, P, d, i = df[keep].reset_index(drop=True), P[keep], d[keep], i[keep]
    rel = P - dense[i]
    cross = rel[:, 0] * (-dt[i, 1]) + rel[:, 1] * dt[i, 0]
    chain = dense_ch[i] + (rel[:, 0] * dt[i, 0] + rel[:, 1] * dt[i, 1])

    # K nearest sections by footprint distance (5 m along x 15 m across rectangle), not by snapping
    cand = stree.query(P, k=14)[1]
    rel_s = P[:, None, :] - mid[cand]
    a = (rel_s * tang[cand]).sum(-1)
    c = (rel_s * norm[cand]).sum(-1)
    fp = np.hypot(np.maximum(np.abs(a) - 2.5, 0), np.maximum(np.abs(c) - 7.5, 0))
    o = np.argsort(fp, axis=1)[:, :K]
    r = np.arange(len(P))[:, None]
    L = dict(sec=cand[r, o], d_foot=fp[r, o], d_cent=np.hypot(a, c)[r, o], along=a[r, o], cross=c[r, o])

    meta = pd.DataFrame(dict(
        track=track, period=per, pid=df.pid.values, x=P[:, 0], y=P[:, 1], chainage=chain, cross=cross, absdist=np.abs(cross),
        d_track=d, height=df.height.values, coh=df.temporal_coherence.values, ampdisp=df.amplitude_dispersion.values,
        rmse=df.rmse.values, inc=df.incidence_angle.values, los_up=df.los_up.values, los_east=df.los_east.values,
        los_north=df.los_north.values, mean_velocity=df.mean_velocity.values, mp_type=df.mp_type.values))
    ts = df[dates].values.astype(np.float32)
    tag = f"{track}_{per}"
    np.savez_compressed(OUT / f"ts_{tag}.npz", ts=ts, dates=np.array(dates), **{f"L_{k}": v for k, v in L.items()})
    meta.to_parquet(OUT / f"meta_{tag}.parquet")
    n30 = int((meta.absdist <= 30).sum())
    print(f"{tag}: {len(meta)} pts (<=150 m), {n30} within 30 m, {len(dates)} dates, "
          f"ts range {np.nanmin(ts):.0f}..{np.nanmax(ts):.0f}", flush=True)

# validate projection against the supplied example file
ex = pd.read_csv(EGMS + r"\EGMS_L2b_037_0763_IW2_VV_2020_2024_1_railway_coordinates.csv")
mm = pd.read_parquet(OUT / "meta_037_0763_IW2_2020_2024.parquet").set_index("pid").loc[ex.pid]
print("validation vs example file (21 pts):")
print("  abs(cross) diff  median/max:", np.abs(mm.absdist.values - ex.distance_to_track.values).round(2).tolist()[:21])
print("  chainage diff    :", (mm.chainage.values - ex.chainage.values).round(1).tolist())
