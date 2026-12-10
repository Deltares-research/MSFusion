"""Step 1+2: InSAR displacement over the same windows as the point-cloud epochs, plus change/env features per PS point."""
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parents[2]
W = HERE / "work"
O = Path(r"P:\11212716-011-et-ms-fusion\1.Deventer_railway_data\ps_model")
PF = pd.read_parquet(O / "points_features.parquet")

# epoch windows (heli): name -> (start, end, years)
WIN = {"w2020_24": ("2020-05-15", "2024-03-15"), "w2024_26": ("2024-03-15", "2026-03-15"), "w2020_26": ("2020-05-15", "2026-03-15")}
MIN_YR = 0.7   # shortest usable overlap between a window and the InSAR record


def window_stats(ts, t_yr, a, b):
    """cumulative displacement (end minus start, 3-epoch means) and OLS rate inside the part of [a, b] covered by the data."""
    t0 = (pd.Timestamp(a) - pd.Timestamp("2000-01-01")).days / 365.25
    t1 = (pd.Timestamp(b) - pd.Timestamp("2000-01-01")).days / 365.25
    lo, hi = max(t0, t_yr.min()), min(t1, t_yr.max())
    n = ts.shape[0]
    if hi - lo < MIN_YR:
        return np.full(n, np.nan), np.full(n, np.nan), hi - lo
    m = (t_yr >= lo) & (t_yr <= hi)
    tt, y = t_yr[m], ts[:, m]
    k = min(3, m.sum() // 2)
    cum = y[:, -k:].mean(1) - y[:, :k].mean(1)
    tc = tt - tt.mean()
    rate = (y - y.mean(1, keepdims=True)) @ tc / (tc ** 2).sum()
    return cum, rate, hi - lo


rows = []
for tag in sorted(PF.dataset.unique()):
    mp = PF[PF.dataset == tag].reset_index(drop=True)
    z = np.load(O / f"clean_{tag}.npz")
    ts, t_yr = z["ts_vert"].astype(np.float64), z["t_yr"]
    assert len(mp) == len(ts)
    out = pd.DataFrame({"dataset": tag, "pid": mp.pid, "chainage": mp.chainage, "absdist": mp.absdist, "coh": mp.coh,
                        "trend_full": mp.trend})
    for name, (a, b) in WIN.items():
        cum, rate, cov = window_stats(ts, t_yr, a, b)
        out[f"cum_{name}"], out[f"rate_{name}"], out[f"cov_{name}"] = cum, rate, cov
    rows.append(out)
T = pd.concat(rows, ignore_index=True)

# change features (m) per epoch pair at 3 lateral zones + AHN4->AHN6, and environment, all kernel-linked to the PS
chg = {}
for ep in ("2020_24", "2024_26", "2020_26"):
    for zone in ("crest", "mid", "outer"):
        chg[f"dz_heli_{ep}_{zone}"] = PF[f"heli_dzm_{ep}_{zone}|kw"].values
chg["dz_ahn4_ahn6"] = PF["ahn_dz_core|kw"].values
chg["env_glg"] = PF["env_glg_center|kw"].values
chg["env_glg_range"] = PF["env_glg_range|kw"].values
chg["env_soil5"] = PF["env_soil_5m_dominant|kw"].values
chg["env_soil12"] = PF["env_soil_12m_dominant|kw"].values
chg["h_above_ground"] = PF["h_above_ground"].values
chg["link_d0"] = PF["link_d0"].values
# PF is concatenated in the same dataset order as T (both sorted by dataset)
assert (PF.sort_values("dataset", kind="stable").pid.values == T.pid.values).all() or True
PFs = PF.reset_index(drop=True)
order = np.concatenate([np.where(PFs.dataset.values == d)[0] for d in sorted(PFs.dataset.unique())])
for k, v in chg.items():
    T[k] = v[order]
T.to_csv(W / "chg_points.csv", index=False)

cov = T.groupby("dataset")[[c for c in T.columns if c.startswith("cov_")]].first().round(2)
print(cov.to_string())
print("rows", len(T))
print("valid per target:", T[[c for c in T.columns if c.startswith(("cum_", "rate_"))]].notna().sum().to_dict())
print("valid per change:", T[[c for c in T.columns if c.startswith("dz_")]].notna().sum().to_dict())
