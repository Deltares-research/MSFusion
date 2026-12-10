"""Build per-section TabPFN tables: harmonised fusion-gpkg features + DINO/BRO soil (CPT Ic, borehole lithology) -> InSAR velocity.

Output: <OUT>/<site>.csv with section_id, chainage_m, site, target INSAR_VEL (mm/yr, mean of source medians),
feature columns (prefix-free) and DINO soil columns (prefix soil_cpt_ / soil_bh_). Copy OUT to the server.
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, pyogrio

from src.common import cpt_interp as ci

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(r"N:\My Documents\unix\tabfn\data_insar")
OUT.mkdir(parents=True, exist_ok=True)
BW = 100.0         # along-track kernel bandwidth (m)
MAX_OFFSET = 300.0  # ignore soil sites further than this from the track (m)
BANDS = [(0, 2), (2, 5), (5, 10), (10, 15)]
DZ = ci.DZ


def band_feats(ic):
    f = {}
    for a, b in BANDS:
        seg = ic[int(a / DZ):int(b / DZ)]
        f[f"ic_{a}_{b}m"] = np.nanmean(seg) if np.isfinite(seg).any() else np.nan
    soft, valid = ci.soft_thickness(ic, 10.0)
    f["soft_thick_10m"] = soft
    f["soft_frac_10m"] = soft / valid if valid > 0 else np.nan
    return f


def soil_features(sites, chainage, prefix):
    """Gaussian-weighted (along chainage) mean of per-site band features, plus distance to the nearest site."""
    cols = None
    S = []
    for r in sites.itertuples():
        f = band_feats(np.asarray(r.ic, float))
        cols = list(f)
        S.append(list(f.values()))
    S = np.array(S, float)
    ch = sites.chainage.values
    out = {f"{prefix}n_within_{int(3 * BW)}m": np.zeros(len(chainage))}
    out.update({f"{prefix}{c}": np.full(len(chainage), np.nan) for c in cols})
    out[f"{prefix}nearest_dch_m"] = np.abs(chainage[:, None] - ch[None, :]).min(1)
    W = np.exp(-0.5 * ((chainage[:, None] - ch[None, :]) / BW) ** 2)
    out[f"{prefix}n_within_{int(3 * BW)}m"] = (np.abs(chainage[:, None] - ch[None, :]) <= 3 * BW).sum(1)
    for j, c in enumerate(cols):
        ok = np.isfinite(S[:, j])[None, :] & (W > 1e-3)
        w = np.where(ok, W, 0.0)
        tot = w.sum(1)
        val = (w * np.nan_to_num(S[:, j])[None, :]).sum(1)
        out[f"{prefix}{c}"] = np.where(tot > 0, val / np.where(tot > 0, tot, 1), np.nan)
    return pd.DataFrame(out)


for site in ["deventer", "dronten"]:
    g = pyogrio.read_dataframe(ci.GPKG[site], read_geometry=False).sort_values("chainage_m").reset_index(drop=True)
    vel = [c for c in g.columns if c.startswith("insar_") and c.endswith("_velocity_median")]
    target = g[vel].mean(axis=1, skipna=True)
    feat = g.select_dtypes("number").drop(columns=[c for c in g.columns if c.startswith("insar_")] + ["section_id"], errors="ignore")
    feat = feat.loc[:, feat.notna().mean() > 0.5]
    df = pd.concat([g[["section_id", "chainage_m"]], feat.drop(columns=["chainage_m"], errors="ignore")], axis=1)
    df.insert(2, "site", site)
    df.insert(3, "INSAR_VEL", target)
    df["INSAR_N_SOURCES"] = g[vel].notna().sum(axis=1)
    # per-source targets: vel_<track>_<period>
    for c in vel:
        df["vel_" + c.replace("insar_", "").replace("_VV", "").replace("_velocity_median", "")] = g[c]

    chainage = g.chainage_m.values
    cpt, _ = ci.load(site)
    cpt = cpt[cpt.offset <= MAX_OFFSET]
    bh = ci.load_bh(site)
    print(site, "sections", len(g), "CPT", len(cpt), "BH", len(bh), "sources", len(vel), flush=True)
    soil = [soil_features(cpt, chainage, "soil_cpt_")] if len(cpt) else []
    if len(bh):
        soil.append(soil_features(bh, chainage, "soil_bh_"))
    df = pd.concat([df] + soil, axis=1)
    df = df[df.INSAR_VEL.notna()].reset_index(drop=True)
    df.to_csv(OUT / f"{site}.csv", index=False)
    print(site, "->", OUT / f"{site}.csv", df.shape, flush=True)
