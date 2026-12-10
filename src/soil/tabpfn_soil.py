"""Shared DINO/BRO soil features: kernel-weighted (along chainage) CPT Ic / borehole lithology band features."""
import numpy as np, pandas as pd

from src.common import cpt_interp as ci

BW = 100.0          # along-track kernel bandwidth (m)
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
    S, cols = [], None
    for r in sites.itertuples():
        f = band_feats(np.asarray(r.ic, float))
        cols = list(f)
        S.append(list(f.values()))
    S = np.array(S, float)
    ch = sites.chainage.values
    dch = chainage[:, None] - ch[None, :]
    W = np.exp(-0.5 * (dch / BW) ** 2)
    out = {f"{prefix}n_within_{int(3 * BW)}m": (np.abs(dch) <= 3 * BW).sum(1),
           f"{prefix}nearest_dch_m": np.abs(dch).min(1)}
    for j, c in enumerate(cols):
        w = np.where(np.isfinite(S[:, j])[None, :] & (W > 1e-3), W, 0.0)
        tot = w.sum(1)
        val = (w * np.nan_to_num(S[:, j])[None, :]).sum(1)
        out[f"{prefix}{c}"] = np.where(tot > 0, val / np.where(tot > 0, tot, 1), np.nan)
    return pd.DataFrame(out)


def site_soil(site, chainage):
    """Soil feature frame for an array of chainages at a site (CPT within MAX_OFFSET of the track + boreholes)."""
    cpt, _ = ci.load(site)
    cpt = cpt[cpt.offset <= MAX_OFFSET]
    bh = ci.load_bh(site)
    print(site, "CPT", len(cpt), "BH", len(bh), flush=True)
    parts = []
    if len(cpt):
        parts.append(soil_features(cpt, chainage, "soil_cpt_"))
    if len(bh):
        parts.append(soil_features(bh, chainage, "soil_bh_"))
    return pd.concat(parts, axis=1) if parts else pd.DataFrame(index=range(len(chainage)))
