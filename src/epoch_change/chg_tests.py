"""Step 3: does point-cloud change (+ environment) say anything about InSAR displacement over the same window?"""
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parents[2]
W = HERE / "work"
T = pd.read_csv(W / "chg_points.csv")
rng = np.random.default_rng(0)
BIN = 25.0
YRS = {"2020_24": 3.83, "2024_26": 2.0, "2020_26": 5.83}

# ---- pairs: (label, InSAR target column, change column, scale change to mm)
PAIRS = []
HELI_MM = 10.0   # masked heli changes are stored in cm
for z in ("crest", "mid", "outer"):
    PAIRS.append((f"Heli 2020-24 {z}", "cum_w2020_24", f"dz_heli_2020_24_{z}", HELI_MM, "mm", 1.0))
    PAIRS.append((f"Heli 2020-26 {z}", "rate_w2020_26", f"dz_heli_2020_26_{z}", HELI_MM / YRS["2020_26"], "mm/yr", YRS["2020_26"]))
    PAIRS.append((f"Heli 2024-26 {z}", "rate_w2024_26", f"dz_heli_2024_26_{z}", HELI_MM / YRS["2024_26"], "mm/yr", YRS["2024_26"]))
PAIRS.append(("AHN4-AHN6 core (vs full-record trend)", "trend_full", "dz_ahn4_ahn6", 1000.0, "mm", 1.0))


def to_bins(col, demean=True):
    """25 m chainage series: per dataset median, optionally demeaned per dataset, then mean across datasets."""
    D = T[["dataset", "chainage", col]].dropna().copy()
    D["b"] = (D.chainage // BIN).astype(int)
    g = D.groupby(["dataset", "b"])[col].median().unstack("b")
    if demean:
        g = g.sub(g.median(axis=1), axis=0)
    return g.mean(axis=0, skipna=True), g.count(axis=0)


nb = int(T.chainage.max() // BIN) + 1


def series(col, demean=True):
    s, n = to_bins(col, demean)
    out = np.full(nb, np.nan)
    out[s.index.values] = s.values
    return out


def rho(a, b):
    ok = ~(np.isnan(a) | np.isnan(b))
    return (spearmanr(a[ok], b[ok])[0] if ok.sum() > 10 else np.nan), int(ok.sum())


def shift_null(a, b, n=500):
    """circular-shift b along chainage (keeps its autocorrelation and gaps); returns the null rho distribution"""
    out = []
    for s in rng.integers(int(0.05 * nb), int(0.95 * nb), n):
        out.append(rho(a, np.roll(b, s))[0])
    return np.array(out)


res = []
for lab, tcol, ccol, sc, unit, yrs in PAIRS:
    a = series(tcol)
    b = series(ccol, demean=False) * sc
    r, n = rho(a, b)
    nul = shift_null(a, b)
    ok = ~(np.isnan(a) | np.isnan(b))
    slope = np.polyfit(b[ok], a[ok], 1)[0] if ok.sum() > 10 else np.nan
    # PS-level Spearman per dataset (not independent across datasets)
    d = T[["dataset", tcol, ccol]].dropna()
    prs = d.groupby("dataset").apply(lambda g: spearmanr(g[tcol], g[ccol])[0] if len(g) > 20 else np.nan)
    # sections where the change clearly exceeds the noise floor (3 cm)
    big = ok & (np.abs(b * yrs) > 10)   # cumulative change above the ~1 cm heli noise floor
    agree = np.mean(np.sign(a[big]) == np.sign(b[big])) if big.sum() >= 5 else np.nan
    res.append(dict(pair=lab, insar=tcol, change=ccol, unit=unit, n_bins=n, rho_bin=r, null95=np.nanpercentile(np.abs(nul), 95),
                    p_shift=float(np.mean(np.abs(nul) >= abs(r))), slope_insar_per_change=slope,
                    rho_ps_med=float(prs.median()), rho_ps_min=float(prs.min()), rho_ps_max=float(prs.max()),
                    n_big=int(big.sum()), sign_agree_big=agree))
R = pd.DataFrame(res)
R.to_csv(W / "chg_pair_tests.csv", index=False)
print(R.drop(columns=["insar", "change"]).round(3).to_string())

# ---- models: PS-level HGB, spatial block CV, null from circularly shifted targets
ENV = ["env_glg", "env_glg_range", "env_soil5", "env_soil12"]
CHG = [c for c in T.columns if c.startswith("dz_heli_2020_24") or c.startswith("dz_heli_2020_26") or c == "dz_ahn4_ahn6"]
SETS = {"location (chainage)": ["chainage"], "environment": ENV, "change": CHG, "change + environment": CHG + ENV,
        "change + env + chainage": CHG + ENV + ["chainage"]}
TARGETS = {"cum_w2020_24": "InSAR cumulative 2020-05 to 2024-03", "trend_full": "InSAR trend (full record)"}


def cv_skill(X, y, groups):
    pred = np.full(len(y), np.nan)
    for tr, te in GroupKFold(5).split(X, y, groups):
        m = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=150, min_samples_leaf=40, random_state=0)
        m.fit(X[tr], y[tr])
        pred[te] = m.predict(X[te])
    base = np.full(len(y), np.nan)
    for tr, te in GroupKFold(5).split(X, y, groups):
        base[te] = y[tr].mean()
    return 1 - np.mean((y - pred) ** 2) / np.mean((y - base) ** 2), spearmanr(y, pred)[0]


T["grp"] = (T.chainage // 300).astype(int)
model_rows = []
for tcol, tlab in TARGETS.items():
    D = T.dropna(subset=[tcol]).copy()
    D[tcol] = D[tcol] - D.groupby("dataset")[tcol].transform("median")
    D = D.sort_values(["dataset", "chainage"]).reset_index(drop=True)
    y = D[tcol].values
    g = D.grp.values
    for sname, cols in SETS.items():
        X = D[cols].values
        sk, rs = cv_skill(X, y, g)
        nulls = []
        if sname in ("change + environment", "environment", "change"):
            for _ in range(15):
                yn = y.copy()
                for ds in D.dataset.unique():
                    ix = np.where(D.dataset.values == ds)[0]
                    yn[ix] = np.roll(y[ix], rng.integers(int(0.1 * len(ix)), int(0.9 * len(ix))))
                nulls.append(cv_skill(X, yn, g)[0])
        model_rows.append(dict(target=tlab, features=sname, skill=sk, rho=rs, null_mean=np.mean(nulls) if nulls else np.nan,
                               null95=np.percentile(nulls, 95) if nulls else np.nan, n=len(D)))
        print(tlab, sname, round(sk, 3), round(rs, 3), (round(np.percentile(nulls, 95), 3) if nulls else ""), flush=True)
pd.DataFrame(model_rows).to_csv(W / "chg_model_skill.csv", index=False)
