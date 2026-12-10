"""Section-level subsurface features from CPTs (Robertson Ic) and boreholes (BRO + DINO), for use as an extra PCA group ("Subsurface").

Each section takes the profile of the nearest sounding along the track within MAXD metres of chainage; sections without a sounding get NaN
(the PCA pipeline imputes them with the median, i.e. neutral). Only the top 6 m are used because boreholes are often just ~2 m deep.
"""
import numpy as np, pandas as pd
from src.common import cpt_interp as CI

MAXD = 250.0
SOFT = 2.95   # Ic / code threshold for clay + peat


def _stats(prof, grid, a, b, min_valid):
    m = (grid >= a) & (grid < b)
    v = prof[m]; v = v[np.isfinite(v)]
    if len(v) * CI.DZ < min_valid:
        return np.nan, np.nan
    return float((v >= SOFT).mean()), float(v.mean())


def sub_features(site, ch):
    C, grid = CI.load(site)
    B = CI.load_bh(site)
    S = pd.concat([C, B], ignore_index=True)
    sc = S.chainage.values
    out = {k: np.full(len(ch), np.nan) for k in ("sub_soft_frac_0_2m", "sub_mean_ic_0_2m", "sub_soft_frac_2_6m", "sub_mean_ic_2_6m")}
    dist = np.full(len(ch), np.nan)
    for i, c in enumerate(ch):
        d = np.abs(sc - c); j = d.argmin()
        if d[j] > MAXD:
            continue
        dist[i] = d[j]
        prof = S.ic.iloc[j]
        out["sub_soft_frac_0_2m"][i], out["sub_mean_ic_0_2m"][i] = _stats(prof, grid, 0, 2, 1.0)
        out["sub_soft_frac_2_6m"][i], out["sub_mean_ic_2_6m"][i] = _stats(prof, grid, 2, 6, 2.0)
    df = pd.DataFrame(out)
    print(f"{site}: {len(S)} soundings; sections with a sounding within {MAXD:.0f} m: {np.isfinite(dist).mean()*100:.0f}%; "
          f"0-2 m features {df.sub_soft_frac_0_2m.notna().mean()*100:.0f}%, 2-6 m {df.sub_soft_frac_2_6m.notna().mean()*100:.0f}%")
    return df
