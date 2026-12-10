"""Build point-level (PS) TabPFN tables: one row per PS point and track/period.

Target trend (mm/yr, LOS). Inputs: point geometry/quality incl. distance to the linked section (pt_*),
a compact set of kernel-linked section features, and DINO soil features at the point's chainage.
Output: <OUT>/points_<site>.csv. Copy OUT to the server.
"""
import re
import sys
from pathlib import Path
import numpy as np, pandas as pd

from src.common import cpt_interp as ci
import tabpfn_soil as ts

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(r"N:\My Documents\unix\tabfn\data_insar")
OUT.mkdir(parents=True, exist_ok=True)
PS = {"deventer": r"P:\11212716-011-et-ms-fusion\1.Deventer_railway_data\ps_model\points_features.parquet",
      "dronten": r"P:\11212716-011-et-ms-fusion\2.Dronten_railway_data\ps_model\points_features.parquet"}

POINT_COLS = ["cross", "abs_cross", "height", "h_above_ground", "coh", "ampdisp", "rmse", "inc", "los_up", "los_east",
              "link_d0", "link_dmean", "link_dcent0", "link_along0", "link_along_absmean", "w_eff_sections"]
# Compact section feature set (kernel-linked '|kw' versions); absent ones are skipped per site
SECTION_BASE = [
    "env_glg_center", "env_glg_range", "env_soil_5m_dominant", "env_soil_12m_dominant", "env_soil_5m_heterogeneous",
    "ahn6_z_median", "ahn6_z_std", "ahn6_roughness_m_r050cm_median", "ahn6_planarity_r050cm_median",
    "ahn6_verticality_r050cm_median", "ahn6_zrel_core", "ahn6_zrel_mid", "ahn6_zrel_outer", "ahn6_zrel_asym",
    "ahn6_crown_slope", "ahn_dz_core",
    "mls_z_std", "mls_roughness_m_r050cm_median", "mls_planarity_r050cm_median", "mls_zrel_core", "mls_zrel_asym",
    "mls_crown_slope",
    "ahn6_anom", "mls_anom", "anom_mean",
    "heli_dzm_2020_24_crest", "heli_dzm_2020_26_crest", "heli_dzm_2020_24_mid",
]

def smooth_by_source(df, col, half_width):
    """Mean of `col` over same-source points within +-half_width m of chainage (point itself included)."""
    res = np.full(len(df), np.nan)
    for _, idx in df.groupby("source").indices.items():
        ch = df["chainage_m"].to_numpy()[idx]
        v = df[col].to_numpy()[idx]
        o = np.argsort(ch)
        chs, cs = ch[o], np.concatenate([[0.0], np.cumsum(v[o])])
        lo = np.searchsorted(chs, chs - half_width, "left")
        hi = np.searchsorted(chs, chs + half_width, "right")
        res[idx[o]] = (cs[hi] - cs[lo]) / (hi - lo)
    return res


def smooth_all_sources(df, col, half_width):
    """Mean over all sources' points within +-half_width m, after removing each source's mean (consensus trend)."""
    v = (df[col] - df.groupby("source")[col].transform("mean")).to_numpy()
    ch = df["chainage_m"].to_numpy()
    o = np.argsort(ch)
    chs, cs = ch[o], np.concatenate([[0.0], np.cumsum(v[o])])
    lo = np.searchsorted(chs, chs - half_width, "left")
    hi = np.searchsorted(chs, chs + half_width, "right")
    res = np.empty(len(df))
    res[o] = (cs[hi] - cs[lo]) / (hi - lo)
    return res


for site, path in PS.items():
    d = pd.read_parquet(path)
    out = pd.DataFrame({"site": site, "track": d["track"].values, "period": d["period"].values,
                        "pid": d["pid"].values, "chainage_m": d["chainage"].values, "trend": d["trend"].values})
    out["source"] = out["track"] + "_" + out["period"]
    # Denoised targets: local mean over same-source points (25/50 m windows) and cross-track consensus (25 m)
    out["trend_s25"] = smooth_by_source(out, "trend", 12.5)
    out["trend_s50"] = smooth_by_source(out, "trend", 25.0)
    out["trend_cons25"] = smooth_all_sources(out, "trend", 12.5)
    out = out.drop(columns=["source"])
    for c in POINT_COLS:
        if c in d:
            out["pt_" + c] = d[c].values
    for b in SECTION_BASE:
        if b + "|kw" in d:
            out[b] = d[b + "|kw"].values
    meta = d["track"].str.extract(r"(\d+)_(\d+)_IW(\d)").astype(float)
    per = d["period"].str.extract(r"(\d{4})_(\d{4})").astype(float)
    out["TRK_ORBIT"], out["TRK_FRAME"], out["TRK_SUBSWATH"] = meta[0].values, meta[1].values, meta[2].values
    out["PERIOD_START"], out["PERIOD_END"] = per[0].values, per[1].values
    out["SITE_CODE"] = int(site == "dronten")
    soil = ts.site_soil(site, out["chainage_m"].to_numpy(float))
    out = pd.concat([out.reset_index(drop=True), soil.reset_index(drop=True)], axis=1)
    out = out[out.trend.notna()].reset_index(drop=True)
    out.to_csv(OUT / f"points_{site}.csv", index=False)
    print(site, "->", OUT / f"points_{site}.csv", out.shape, flush=True)
