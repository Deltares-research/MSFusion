"""Step 7: rerun InSAR correlation/prediction with masked change features; add masked columns to the heli gpkg."""
from pathlib import Path
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, geopandas as gpd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

W = Path(r"D:\et-ms-fusion\work")
D = Path(r"P:\11212716-011-et-ms-fusion\1.Deventer_railway_data")
X = pd.read_csv(W / "sections_features.csv")
T = pd.read_csv(W / "targets.csv")
H = pd.read_csv(W / "heli_features.csv").drop(columns="chainage_m")
CM = pd.read_csv(W / "heli_changes_masked.csv").drop(columns="chainage_m")
mc = [c for c in CM if c != "section_id"]
M = X.merge(T.drop(columns="chainage_m"), on="section_id").merge(H, on="section_id").merge(CM, on="section_id")
M = M[M.insar_npts >= 3].reset_index(drop=True)
M["block"] = (M.chainage_m // 500).astype(int)
rep = ["== Masked change vs InSAR (Spearman) =="]
for ins, c in (("insar_p2_vel_c", "dzm_2020_24_crest"), ("insar_p2_vel_c", "dzm_2020_24_mid"), ("insar_p2_vel_c", "dzm_2020_24_outer"),
               ("insar_vel", "dzm_2020_26_crest"), ("insar_vel", "dzm_2020_26_mid"), ("insar_vel", "dzm_2020_26_outer")):
    d = M[[ins, c]].dropna(); r, p = stats.spearmanr(d[ins], d[c])
    rep.append(f"  {ins} vs {c}: n={len(d)} rho {r:+.3f} (p={p:.2g})")
for z in ("crest", "mid", "outer"):
    d = M[["insar_vel", f"dzm_2020_26_{z}_p90abs"]].dropna()
    rep.append(f"  |InSAR vel| vs {z} p90abs change: n={len(d)} rho {stats.spearmanr(d.insar_vel.abs(), d.iloc[:,1])[0]:+.3f}")

def ok(c): return not c.endswith(("_z_median", "_z_p10", "_z_p90", "_n_points", "_source")) and not any(k in c for k in ("red_", "green_", "blue_", "dens_"))
base = [c for c in X.columns if c.startswith(("env_", "ahn4_", "ahn6_", "mls_", "d_mls_ahn6", "d_ahn6_ahn4")) and ok(c)] + ["ahn_dz_core"]
hel = [c for c in H.columns if c.startswith("heli") and ok(c)]
mcf = [c for c in mc if not c.endswith("_frac")]
def cv(f, t):
    d = M[M[t].notna()].reset_index(drop=True); y = np.clip(d[t].values, *np.percentile(d[t], [1, 99])); p = np.full(len(d), np.nan)
    for tr, te in GroupKFold(5).split(d, y, d.block):
        p[te] = HistGradientBoostingRegressor(max_depth=3, learning_rate=.05, max_iter=250, min_samples_leaf=25, l2_regularization=1., random_state=0).fit(d.loc[tr, f], y[tr]).predict(d.loc[te, f])
    return stats.spearmanr(p, y)[0]
M["abs"] = M.insar_vel.abs()
rep.append("\n== InSAR prediction (HGB, block CV) ==")
for nm, f in (("base", base), ("base+heli", base + hel), ("base+heli+masked change", base + hel + mcf), ("masked change only", mcf)):
    rep.append(f"  {nm:26s} signed {cv(f,'insar_vel'):+.3f}  |vel| {cv(f,'abs'):+.3f}")
rep.append("\n== Predict masked change from static features ==")
st = [c for c in base if not c.startswith("d_")]
for t in ("dzm_2020_26_crest", "dzm_2020_26_mid", "dzm_2020_26_outer", "dzm_2020_26_mid_p90abs"):
    rep.append(f"  {t:26s} static {cv(st,t):+.3f} | chainage-only {cv(['chainage_m'],t):+.3f}")

g = gpd.read_file(D / "Deventer_ET_fusion_heli.gpkg")
g = g.drop(columns=[c for c in g.columns if c.startswith("dzm_")]).merge(CM, on="section_id", how="left")
g = g.rename(columns={c: "heli_" + c for c in mc})
g.to_file(D / "Deventer_ET_fusion_heli.gpkg", layer="cross_sections", driver="GPKG")
rep.append(f"\ngpkg updated: {g.shape}, added {len(mc)} masked change columns (prefix heli_dzm_)")
(W / "masked_report.txt").write_text("\n".join(rep), encoding="utf-8")
print("\n".join(rep))
