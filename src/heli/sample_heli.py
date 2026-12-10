"""Sample helicopter LAZ epochs onto the Deventer cross-section scheme (5 m sections, 0.25 m lateral bins,
PCA features at r=0.5 and 1.0 m, max 128 neighbours), same columns as Deventer_ET_profiles.csv.gz.

usage: python sample_heli.py <epoch yyyymmdd> [--voxel 0.12] [--limit-tiles N]
"""
import argparse, glob, io, os, re, sys, zipfile
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd, geopandas as gpd, laspy
from scipy.spatial import cKDTree

D = r"P:\11212716-011-et-ms-fusion\1.Deventer_railway_data"
ZIPS = sorted(glob.glob(D + r"\new_pointclouds\dl_*.zip"))
OUT = os.path.join(D, "new_pointclouds", "sampled")
HALF, BIN, NB, SEC = 7.5, 0.25, 60, 5.0
RADII = [(0.5, "r050cm"), (1.0, "r100cm")]
KMAX = 128
BLOCK_SECTIONS = 10
MIN_NB = 5
FEATS = ["roughness_m", "signed_plane_residual_m", "verticality", "omnivariance", "planarity", "linearity",
         "anisotropy", "eigenentropy", "surface_variation", "eig1", "eig2", "eig3"]

G = gpd.read_file(os.path.join(D, "Deventer_ET_fusion.gpkg"))[["section_id", "chainage_m", "s_start_m", "s_end_m", "geometry"]]
G = G.sort_values("chainage_m").reset_index(drop=True)
P0 = np.array([list(g.coords[0]) for g in G.geometry])
P1 = np.array([list(g.coords[-1]) for g in G.geometry])
MID = (P0 + P1) / 2
NRM = (P1 - P0) / np.linalg.norm(P1 - P0, axis=1)[:, None]
TAN = np.gradient(MID, axis=0)
TAN /= np.linalg.norm(TAN, axis=1)[:, None]
CH = G.chainage_m.values
LEN = G.s_end_m.max()
MIDTREE = cKDTree(MID)


def list_tiles(epoch):
    seen = {}
    for z in ZIPS:
        for i in zipfile.ZipFile(z).infolist():
            if i.filename.endswith(".laz") and f"heli_FP_{epoch}" in i.filename:
                seen.setdefault(os.path.basename(i.filename), (z, i.filename))
    return seen


def read_tile(args):
    zpath, member, voxel = args
    name = os.path.basename(member)
    x0, y0 = [int(v) for v in re.findall(r"LL(\d+)_(\d+)", name)[0]]
    d, _ = MIDTREE.query([x0 + 50, y0 + 50])
    if d > 71 + 20:
        return None
    las = laspy.read(io.BytesIO(zipfile.ZipFile(zpath).read(member)))
    xy = np.column_stack([las.x, las.y])
    dist, k = MIDTREE.query(xy, distance_upper_bound=12.0)
    ok = np.isfinite(dist)
    if not ok.any():
        return None
    k = k[ok]
    rel = xy[ok] - MID[k]
    along = (rel * TAN[k]).sum(1)
    cross = (rel * NRM[k]).sum(1)
    chain = CH[k] + along
    keep = (np.abs(cross) <= HALF) & (chain >= 0) & (chain < LEN)
    if not keep.any():
        return None
    sel = np.flatnonzero(ok)[keep]
    out = dict(chain=chain[keep], cross=cross[keep], z=np.asarray(las.z)[sel],
               inten=np.asarray(las.intensity)[sel].astype(np.float32))
    for c in ("red", "green", "blue"):
        out[c] = np.asarray(getattr(las, c))[sel].astype(np.float32) if c in las.point_format.dimension_names else np.full(sel.size, np.nan, np.float32)
    df = pd.DataFrame(out)
    if voxel:
        key = (np.floor(df.chain / voxel).astype(np.int64) * 100003 + np.floor((df.cross + 10) / voxel).astype(np.int64)) * 100003 \
            + np.floor(df.z / voxel).astype(np.int64)
        df = df.loc[~pd.Series(key).duplicated().values]
    return df


def process_block(args):
    df, b0, b1, ncore = args
    chain = df.chain.values
    pts = np.column_stack([chain, df.cross.values, df.z.values])
    tree = cKDTree(pts)
    core = np.flatnonzero((chain >= b0) & (chain < b1))
    if core.size == 0:
        return None
    res = {}
    n = len(pts)
    for r, tag in RADII:
        arr = np.full((core.size, len(FEATS)), np.nan)
        nn = np.zeros(core.size, np.int32)
        for s in range(0, core.size, 40000):
            ci = core[s:s + 40000]
            dist, idx = tree.query(pts[ci], k=KMAX, distance_upper_bound=r, workers=1)
            m = idx < n
            cnt = m.sum(1)
            nn[s:s + len(ci)] = cnt
            P = pts[np.where(m, idx, 0)]
            w = m[..., None]
            mu = (P * w).sum(1) / np.maximum(cnt, 1)[:, None]
            Q = (P - mu[:, None, :]) * w
            cov = np.einsum("nki,nkj->nij", Q, Q) / np.maximum(cnt, 1)[:, None, None]
            good = cnt >= MIN_NB
            cov[~good] = np.eye(3)
            ev, evec = np.linalg.eigh(cov)
            l3, l2, l1 = np.maximum(ev[:, 0], 0), np.maximum(ev[:, 1], 0), np.maximum(ev[:, 2], 1e-18)
            nrm = evec[:, :, 0]
            nrm = nrm * np.where(nrm[:, 2] < 0, -1, 1)[:, None]
            resid = ((pts[ci] - mu) * nrm).sum(1)
            tot = l1 + l2 + l3
            e = np.stack([l1, l2, l3], 1) / tot[:, None]
            with np.errstate(divide="ignore", invalid="ignore"):
                ent = -np.nansum(np.where(e > 0, e * np.log(e), 0), 1)
            f = np.column_stack([np.abs(resid), resid, 1 - np.abs(nrm[:, 2]), (l1 * l2 * np.maximum(l3, 1e-18)) ** (1 / 3),
                                 (l2 - l3) / l1, (l1 - l2) / l1, (l1 - l3) / l1, ent, l3 / tot, l1, l2, l3])
            f[~good] = np.nan
            arr[s:s + len(ci)] = f
        cr = np.abs(pts[core, 1])
        edge = (cr > HALF - r) | (pts[core, 0] < r) | (pts[core, 0] > LEN - r)
        res[tag] = (arr, nn, edge)
    sec = np.minimum((chain[core] // SEC).astype(int), len(G) - 1)
    cb = np.clip(((df.cross.values[core] + HALF) // BIN).astype(int), 0, NB - 1)
    t = pd.DataFrame({"sec": sec, "cross_bin": cb, "z": df.z.values[core], "intensity": df.inten.values[core],
                      "red": df.red.values[core], "green": df.green.values[core], "blue": df.blue.values[core]})
    for r, tag in RADII:
        arr, nn, edge = res[tag]
        t[f"valid_fraction_{tag}"] = (nn >= MIN_NB).astype(float)
        t[f"nbr_{tag}"] = nn
        t[f"edge_fraction_{tag}"] = edge.astype(float)
        t[f"capped_fraction_{tag}"] = (nn >= KMAX).astype(float)
        for j, fn in enumerate(FEATS):
            t[f"{fn}_{tag}"] = arr[:, j]
    return agg(t, ["sec", "cross_bin"]), agg(t, ["sec"])


def agg(t, keys):
    g = t.groupby(keys)
    o = pd.DataFrame({
        "n_points": g.size(),
        "z_median": g.z.median(), "z_p10": g.z.quantile(0.1), "z_p90": g.z.quantile(0.9), "z_std": g.z.std(),
        "intensity_median": g.intensity.median(), "red_median": g.red.median(),
        "green_median": g.green.median(), "blue_median": g.blue.median()})
    for r, tag in RADII:
        o[f"valid_fraction_{tag}"] = g[f"valid_fraction_{tag}"].mean()
        o[f"median_neighbors_{tag}"] = g[f"nbr_{tag}"].median()
        o[f"edge_fraction_{tag}"] = g[f"edge_fraction_{tag}"].mean()
        o[f"capped_fraction_{tag}"] = g[f"capped_fraction_{tag}"].mean()
    for r, tag in RADII:
        for fn in FEATS:
            c = f"{fn}_{tag}"
            o[f"{c}_median"] = g[c].median()
            o[f"{c}_std"] = g[c].std()
    return o.reset_index()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("epoch")
    ap.add_argument("--voxel", type=float, default=0.0)
    ap.add_argument("--limit-tiles", type=int, default=0)
    ap.add_argument("--workers", type=int, default=14)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    tiles = list_tiles(a.epoch)
    items = [(z, m, a.voxel) for z, m in tiles.values()]
    if a.limit_tiles:
        items = items[:a.limit_tiles]
    print(a.epoch, len(items), "tiles", flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        parts = [p for p in ex.map(read_tile, items) if p is not None]
        if not parts:
            print("no points in corridor"); return
        df = pd.concat(parts, ignore_index=True).sort_values("chain").reset_index(drop=True)
        print("corridor points", len(df), flush=True)
        BL = BLOCK_SECTIONS * SEC
        ch = df.chain.values
        jobs = []
        for b0 in np.arange(0, LEN, BL):
            lo, hi = np.searchsorted(ch, [b0 - 1.0, b0 + BL + 1.0])
            if hi > lo:
                jobs.append((df.iloc[lo:hi], b0, b0 + BL, 0))
        prof, sect = [], []
        for i, r in enumerate(ex.map(process_block, jobs)):
            if r is not None:
                prof.append(r[0]); sect.append(r[1])
            if i % 10 == 0:
                print("block", i, "/", len(jobs), flush=True)
    name = f"HELI{a.epoch}" + (f"_v{int(round(a.voxel * 100))}" if a.voxel else "")
    meta = G[["section_id", "chainage_m", "s_start_m", "s_end_m"]].copy()
    meta["sec"] = np.arange(len(G))
    P = pd.concat(prof).merge(meta, on="sec").drop(columns="sec")
    P["cross_bin_mid_m"] = -HALF + BIN * (P.cross_bin + 0.5)
    P.insert(0, "source", name)
    S = pd.concat(sect).merge(meta, on="sec").drop(columns="sec")
    S.insert(0, "source", name)
    P.to_csv(os.path.join(OUT, f"{name}_profiles.csv.gz"), index=False)
    S.to_csv(os.path.join(OUT, f"{name}_sections.csv"), index=False)
    print("done", name, P.shape, S.shape, flush=True)


if __name__ == "__main__":
    main()
