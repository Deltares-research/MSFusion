"""Step 5: add heli epochs (2020/2024/2026, 0.12 m voxel) to the analysis.
 (1) heli shape/geometry features + change features, (2) signatures/anomalies per epoch, (3) InSAR vs heli dz,
 (4) InSAR prediction with heli features, (5) is change predictable from static data, (6) AHN -> heli2026 translation.
Outputs: work/heli_features.csv, heli_changes.csv, heli_anomalies.csv, heli_report.txt, outputs/22-25
"""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.preprocessing import RobustScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest, HistGradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parents[2]
W, OUT = HERE / "work", HERE / "outputs"
D = Path(r"P:\11212716-011-et-ms-fusion\1.Deventer_railway_data")
S = D / "new_pointclouds" / "sampled"
EP = {"heli2020": "HELI20200507_v12", "heli2024": "HELI20240321_v12", "heli2026": "HELI20260328_v12"}
rep = []

X = pd.read_csv(W / "sections_features.csv")
T = pd.read_csv(W / "targets.csv")
A = pd.read_csv(W / "signatures_anomalies.csv")
ids = X.section_id.tolist()
ch = X.chainage_m.values
mid = np.sort(pd.read_csv(S / (EP["heli2020"] + "_profiles.csv.gz"), usecols=["cross_bin_mid_m"]).cross_bin_mid_m.unique())
m_abs = np.abs(mid)
CHAN = ["z_median", "n_points", "roughness_m_r050cm_median", "planarity_r050cm_median", "linearity_r050cm_median",
        "verticality_r050cm_median", "surface_variation_r050cm_median", "signed_plane_residual_m_r050cm_median", "intensity_median"]
GEOM = ["roughness_m_r050cm_median", "planarity_r050cm_median", "linearity_r050cm_median", "verticality_r050cm_median",
        "surface_variation_r050cm_median", "signed_plane_residual_m_r050cm_median", "z_std", "roughness_m_r100cm_median",
        "planarity_r100cm_median", "surface_variation_r100cm_median", "signed_plane_residual_m_r100cm_median"]
SHAPE = ["zrel_core", "zrel_mid", "zrel_outer", "rough_core", "rough_mid", "rough_outer", "zrel_asym",
         "zrel_min_outer", "zrel_max_outer", "crown_slope", "planar_core", "lin_outer"]

# ---- (1) features ----
def tensor(f):
    p = pd.read_csv(S / (f + "_profiles.csv.gz"))
    sid = {s: i for i, s in enumerate(ids)}
    Tn = np.full((len(ids), 60, len(CHAN)), np.nan, dtype="float32")
    Tn[p.section_id.map(sid).values, p.cross_bin.values] = p[CHAN].values
    return Tn

def shape_feats(Tn, s):
    z, n, rough = Tn[:, :, 0], Tn[:, :, 1], Tn[:, :, 2]
    zr = z - np.nanmedian(z[:, m_abs <= 1.0], axis=1)[:, None]
    f = pd.DataFrame(index=range(len(Tn)))
    for name, sel in (("core", m_abs <= 2.5), ("mid", (m_abs > 2.5) & (m_abs <= 5)), ("outer", m_abs > 5)):
        f[f"{s}_zrel_{name}"] = np.nanmedian(zr[:, sel], axis=1)
        f[f"{s}_rough_{name}"] = np.nanmedian(rough[:, sel], axis=1)
        f[f"{s}_dens_{name}"] = np.nanmean(n[:, sel], axis=1)
    L, R = mid < 0, mid > 0
    f[f"{s}_zrel_asym"] = np.nanmedian(zr[:, R], axis=1) - np.nanmedian(zr[:, L], axis=1)
    f[f"{s}_zrel_min_outer"] = np.nanmin(np.where(m_abs > 3, zr, np.nan), axis=1)
    f[f"{s}_zrel_max_outer"] = np.nanmax(np.where(m_abs > 3, zr, np.nan), axis=1)
    f[f"{s}_crown_slope"] = np.nanmedian(zr[:, (m_abs > 1) & (m_abs <= 4)], axis=1) / 2.5
    f[f"{s}_planar_core"] = np.nanmedian(Tn[:, :, 3][:, m_abs <= 2.5], axis=1)
    f[f"{s}_lin_outer"] = np.nanmedian(Tn[:, :, 4][:, m_abs > 5], axis=1)
    f[f"{s}_empty_bins"] = np.isnan(z).mean(axis=1)
    return f

import warnings; warnings.filterwarnings("ignore")
TEN, HF = {}, []
for s, f in EP.items():
    TEN[s] = tensor(f)
    sc = pd.read_csv(S / (f + "_sections.csv")).set_index("section_id").reindex(ids).reset_index(drop=True)
    g = sc[[c for c in GEOM if c in sc]].copy(); g.columns = [f"{s}_{c}" for c in g.columns]
    HF.append(pd.concat([g, shape_feats(TEN[s], s)], axis=1))
H = pd.concat(HF, axis=1)
H.insert(0, "section_id", ids); H.insert(1, "chainage_m", ch)
H.to_csv(W / "heli_features.csv", index=False)

# ---- change features (offset-corrected, relative to crest reference) ----
off = pd.read_csv(W / "heli_dz_sections.csv", index_col=0).reindex(ids)
Z = {s: TEN[s][:, :, 0] - (off[f"offset_{k}_cm"].values[:, None] / 100) for s, k in
     (("heli2020", "2020-05"), ("heli2024", "2024-03"), ("heli2026", "2026-03"))}
Rg = {s: TEN[s][:, :, 2] for s in EP}
C = pd.DataFrame({"section_id": ids, "chainage_m": ch})
for a, b, tag in (("heli2024", "heli2020", "2020_24"), ("heli2026", "heli2024", "2024_26"), ("heli2026", "heli2020", "2020_26")):
    dz = (Z[a] - Z[b]) * 100
    for name, sel in (("crest", m_abs <= 2), ("mid", (m_abs > 2) & (m_abs <= 5)), ("outer", m_abs > 5)):
        C[f"dz_{tag}_{name}"] = np.nanmedian(dz[:, sel], axis=1)
        C[f"dz_{tag}_{name}_p90abs"] = np.nanpercentile(np.abs(dz[:, sel]), 90, axis=1)
    C[f"drough_{tag}"] = (np.nanmedian(Rg[a][:, m_abs <= 5], axis=1) - np.nanmedian(Rg[b][:, m_abs <= 5], axis=1)) * 100
C["dz_mag_20_26"] = C[["dz_2020_26_crest_p90abs", "dz_2020_26_mid_p90abs"]].mean(axis=1)
C.to_csv(W / "heli_changes.csv", index=False)
rep.append("== Change features: section medians (cm) ==\n" + C.drop(columns=["section_id", "chainage_m"]).describe().loc[["count", "50%", "std", "min", "max"]].T.round(2).to_string())

# ---- (2) signatures / anomalies per heli epoch ----
def detrend(d, win=21): return d - d.rolling(win, center=True, min_periods=5).median()
def anomaly(cols, X_):
    d = detrend(X_[cols]).replace([np.inf, -np.inf], np.nan)
    ok = d.notna().mean(axis=1) > 0.8
    d = d.loc[:, d[ok].notna().mean() > 0.9]
    Zs = np.clip(RobustScaler().fit_transform(SimpleImputer(strategy="median").fit_transform(d[ok])), -8, 8)
    pca = PCA(n_components=min(10, Zs.shape[1])).fit(Zs)
    npc = max(int(np.searchsorted(np.cumsum(pca.explained_variance_ratio_), .85)) + 1, 3)
    P5 = pca.transform(Zs)[:, :npc]
    iso = -IsolationForest(n_estimators=400, random_state=0).fit(Zs).score_samples(Zs)
    mah = np.sqrt(((P5 / P5.std(0)) ** 2).sum(1))
    ae = MLPRegressor(hidden_layer_sizes=(32, 4, 32), max_iter=800, random_state=0).fit(Zs, Zs)
    rec = ((ae.predict(Zs) - Zs) ** 2).mean(1)
    rz = np.abs(Zs).mean(1)
    rk = lambda a: stats.rankdata(a) / len(a)
    out = pd.Series(np.nan, index=X_.index); out[ok] = (rk(iso) + rk(mah) + rk(rec) + rk(rz)) / 4
    return out

XH = pd.concat([X, H.drop(columns=["section_id", "chainage_m"])], axis=1)
HA = pd.DataFrame({"section_id": ids, "chainage_m": ch})
for s in EP:
    HA[f"{s}_anom"] = anomaly([f"{s}_{c}" for c in GEOM + SHAPE if f"{s}_{c}" in XH and not c.startswith("dens")], XH)
    print("anom", s, flush=True)
HA["ahn6_anom"], HA["mls_anom"], HA["ahn4_anom"] = A.ahn6_anom, A.mls_anom, A.ahn4_anom
HA["heli_mean_anom"] = HA[[f"{s}_anom" for s in EP]].mean(axis=1)
# change anomaly: robust magnitude of change features
cc = [c for c in C if c.startswith(("dz_", "drough_")) and "p90abs" not in c]
HA["change_anom"] = np.nan
cz = np.abs(RobustScaler().fit_transform(SimpleImputer(strategy="median").fit_transform(C[cc]))).mean(axis=1)
HA["change_anom"] = np.where(C[cc].notna().mean(axis=1) > .8, stats.rankdata(cz) / len(cz), np.nan)
HA.to_csv(W / "heli_anomalies.csv", index=False)
cm = HA[[f"{s}_anom" for s in EP] + ["ahn4_anom", "ahn6_anom", "mls_anom", "change_anom"]].corr("spearman")
rep.append("\n== Anomaly score Spearman (heli epochs vs AHN/MLS vs change) ==\n" + cm.round(2).to_string())

# ---- (3) InSAR vs heli dz ----
M = T.merge(C.drop(columns="chainage_m"), on="section_id")
M = M[M.insar_npts >= 3]
rep.append(f"\n== InSAR vs heli change (n sections with InSAR>=3pts & heli): ==")
for ins, dzc, nm in (("insar_p2_vel_c", "dz_2020_24_crest", "InSAR 2020-24 vs dz 2020->24 crest"),
                     ("insar_p2_vel_c", "dz_2020_24_mid", "InSAR 2020-24 vs dz 2020->24 mid"),
                     ("insar_vel", "dz_2020_26_crest", "InSAR mean vs dz 2020->26 crest"),
                     ("insar_vel", "dz_2020_26_mid", "InSAR mean vs dz 2020->26 mid"),
                     ("insar_vel", "drough_2020_26", "InSAR mean vs d_roughness 2020->26")):
    d = M[[ins, dzc]].dropna()
    rep.append(f"  {nm}: n={len(d)}, spearman {stats.spearmanr(d[ins], d[dzc])[0]:+.3f} (p={stats.spearmanr(d[ins], d[dzc])[1]:.2g})")
d = M[["insar_vel", "dz_mag_20_26"]].dropna()
rep.append(f"  |InSAR vel| vs |dz| magnitude: {stats.spearmanr(d.insar_vel.abs(), d.dz_mag_20_26)[0]:+.3f}")

# ---- shared CV helper ----
BL = 500
XH["block"] = (XH.chainage_m // BL).astype(int)
def hgb(): return HistGradientBoostingRegressor(max_depth=3, learning_rate=.05, max_iter=250, min_samples_leaf=25, l2_regularization=1., random_state=0)
def cv(feats, y, data, w=None):
    ok = y.notna().values & data[feats].notna().any(axis=1).values
    d, yy = data[ok].reset_index(drop=True), np.clip(y[ok].values, *np.nanpercentile(y[ok], [1, 99]))
    pred = np.full(len(d), np.nan)
    for tr, te in GroupKFold(5).split(d, yy, d.block):
        pred[te] = hgb().fit(d.loc[tr, feats], yy[tr], sample_weight=None if w is None else np.sqrt(w[ok][tr])).predict(d.loc[te, feats])
    return stats.spearmanr(pred, yy)[0], len(d)

def cols(pref): return [c for c in XH.columns if c.startswith(pref) and not c.endswith(("_z_median", "_z_p10", "_z_p90", "_n_points", "_source"))
                      and "red_median" not in c and "green_median" not in c and "blue_median" not in c and "dens_" not in c]
ENV, AHN4, AHN6, MLS = cols("env_"), cols("ahn4_"), cols("ahn6_"), cols("mls_")
HEL = [c for p in EP for c in cols(p + "_")]
BASE = ENV + AHN4 + AHN6 + MLS + [c for c in XH if c.startswith(("d_mls_ahn6", "d_ahn6_ahn4"))] + ["ahn_dz_core"]
XH = XH.merge(T[["section_id", "insar_vel", "insar_npts"]], on="section_id").merge(C.drop(columns="chainage_m"), on="section_id")

# ---- (4) InSAR prediction with heli added ----
rep.append("\n== (4) InSAR velocity prediction, HGB, spatial block CV (rho out-of-block; earlier null 0.01 +/- 0.02) ==")
ok = XH.insar_npts >= 3
for nm, f in (("base (env+AHN+MLS)", BASE), ("heli only", HEL), ("base+heli", BASE + HEL),
              ("base+heli+change", BASE + HEL + [c for c in C if c.startswith(("dz_", "drough_")) and c != "dz_mag_20_26"])):
    r, n = cv(f, XH.insar_vel.where(ok), XH, w=XH.insar_npts.values)
    r2, _ = cv(f, XH.insar_vel.abs().where(ok), XH, w=XH.insar_npts.values)
    rep.append(f"  {nm:22s} n={n}  signed rho {r:+.3f}   |vel| rho {r2:+.3f}")
    print(nm, round(r, 3), round(r2, 3), flush=True)

# ---- (5) is change predictable from static data? ----
rep.append("\n== (5) Predict heli change from static features (HGB, block CV) ==")
static = ENV + AHN4 + AHN6 + MLS
for tgt in ("dz_2020_26_crest", "dz_2020_26_mid", "dz_mag_20_26", "drough_2020_26"):
    r0, n = cv(static, XH[tgt], XH)
    r1, _ = cv(static + cols("heli2020_"), XH[tgt], XH)
    r2, _ = cv(["chainage_m"], XH[tgt], XH)
    rep.append(f"  {tgt:20s} n={n} static {r0:+.3f} | static+heli2020 {r1:+.3f} | chainage-only {r2:+.3f}")
    print(tgt, round(r0, 3), round(r1, 3), flush=True)

# ---- (6) translation AHN -> heli2026 (section level shape/geometry) ----
rep.append("\n== (6) Feature translation AHN6(+AHN4) -> heli2026, section-level (HGB, block CV, Spearman) ==")
src = AHN4 + AHN6
tr_rows = []
for c in [f"heli2026_{c}" for c in ("roughness_m_r050cm_median", "planarity_r050cm_median", "surface_variation_r050cm_median", "rough_core", "rough_outer", "zrel_outer", "zrel_asym", "crown_slope")]:
    r_n, n = cv(src, XH[c], XH)
    r_raw = stats.spearmanr(XH["ahn6_" + c.split("_", 1)[1]], XH[c], nan_policy="omit")[0] if "ahn6_" + c.split("_", 1)[1] in XH else np.nan
    tr_rows.append(dict(target=c, n=n, raw_ahn6_rho=round(r_raw, 3), translated_rho=round(r_n, 3)))
rep.append(pd.DataFrame(tr_rows).to_string(index=False))
# anomaly agreement before/after
rep.append(f"  anomaly rho heli2026 vs AHN6 raw {stats.spearmanr(HA.heli2026_anom, HA.ahn6_anom, nan_policy='omit')[0]:+.3f}, "
           f"vs MLS {stats.spearmanr(HA.heli2026_anom, HA.mls_anom, nan_policy='omit')[0]:+.3f}, vs heli2020 {stats.spearmanr(HA.heli2026_anom, HA.heli2020_anom, nan_policy='omit')[0]:+.3f}")

# ---- plots ----
fig, ax = plt.subplots(4, 1, figsize=(16, 12), sharex=True)
for s in EP: ax[0].plot(ch, HA[f"{s}_anom"], lw=.7, label=s)
ax[0].plot(ch, HA.mls_anom, lw=.7, color="k", label="mls", alpha=.6); ax[0].legend(ncol=4, fontsize=7); ax[0].set_ylabel("anomaly (rank)")
ax[1].plot(ch, HA.change_anom, color="tab:red", lw=.8); ax[1].set_ylabel("change anomaly")
for nm in ("dz_2020_26_crest", "dz_2020_26_mid", "dz_2020_26_outer"): ax[2].plot(ch, C[nm].rolling(5, center=True, min_periods=1).median(), lw=.8, label=nm)
ax[2].set_ylim(-8, 8); ax[2].legend(fontsize=7); ax[2].set_ylabel("dz 2020->26 (cm)")
ax[3].plot(ch, T.insar_vel, color="tab:purple", lw=.7); ax[3].set_ylabel("InSAR vel"); ax[3].set_xlabel("chainage (m)")
for a in ax: a.grid(alpha=.2)
plt.tight_layout(); plt.savefig(OUT / "22_heli_signatures_change.png", dpi=90); plt.close()

fig, ax = plt.subplots(1, 3, figsize=(17, 5))
for a, (xc, yc) in zip(ax, (("dz_2020_26_crest", "insar_vel"), ("dz_2020_26_mid", "insar_vel"), ("dz_mag_20_26", "insar_vel"))):
    d = M[[xc, yc]].dropna(); a.scatter(d[xc], d[yc], s=6, alpha=.5); a.set_xlabel(xc); a.set_ylabel(yc)
    a.set_title(f"rho={stats.spearmanr(d[xc], d[yc])[0]:+.2f}, n={len(d)}")
plt.tight_layout(); plt.savefig(OUT / "23_insar_vs_heli_dz.png", dpi=90); plt.close()
(W / "heli_report.txt").write_text("\n".join(rep), encoding="utf-8")
print("\n".join(rep))
