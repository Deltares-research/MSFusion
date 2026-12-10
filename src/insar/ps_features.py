"""Step 3: point features = geometry + distance-aware links to sections (section, profile-bin, heli, env, signature features)."""
import json
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parents[2]
W = HERE / "work"
O = Path(r"P:\11212716-011-et-ms-fusion\1.Deventer_railway_data\ps_model")
SIGMA = 6.0   # m, kernel width on point-to-section footprint distance
K = 6

PT = pd.read_parquet(O / "points_clean.parquet")
X = pd.read_csv(W / "sections_features.csv")
HF = pd.read_csv(W / "heli_features.csv")
HM = pd.read_csv(W / "heli_changes_masked.csv")
SG = pd.read_csv(W / "signatures_anomalies.csv")
for d in (HF, HM, SG):
    assert (d.section_id.values == X.section_id.values).all()
prof = np.load(W / "profile_tensors.npz", allow_pickle=True)
chan = list(prof["chan"])

# ---- curated section-level feature tables (group -> columns) ----
base = ["z_std", "roughness_m_r050cm_median", "planarity_r050cm_median", "surface_variation_r050cm_median",
        "verticality_r050cm_median", "roughness_m_r100cm_median", "planarity_r100cm_median",
        "zrel_core", "zrel_mid", "zrel_outer", "zrel_asym", "crown_slope", "rough_core", "rough_outer", "dens_core"]
SEC = {}
for s in ("ahn4", "ahn6", "mls"):
    for f in base:
        if f"{s}_{f}" in X:
            SEC[f"{s}_{f}"] = ("ahn" if s != "mls" else "mls", X[f"{s}_{f}"].values)
SEC["ahn_dz_core"] = ("ahn", X["ahn_dz_core"].values)
SEC["ahn6_z_median"] = ("geom", X["ahn6_z_median"].values)
for c in ("env_glg_center", "env_glg_range", "env_soil_5m_dominant", "env_soil_12m_dominant", "env_soil_5m_heterogeneous"):
    SEC[c] = ("env", X[c].values)
for c in [c for c in HM.columns if c.startswith("dzm_") and not c.endswith("_frac") and not c.endswith("_p90abs")] + \
         [c for c in HM.columns if c.startswith("dzm_") and c.endswith("_p90abs")]:
    SEC["heli_" + c] = ("heli", HM[c].values)
for c in ("heli2026_roughness_m_r050cm_median", "heli2026_planarity_r050cm_median", "heli2020_roughness_m_r050cm_median",
          "heli2020_planarity_r050cm_median"):
    if c in HF:
        SEC[c] = ("heli", HF[c].values)
for c in ("ahn4_anom", "ahn6_anom", "mls_anom", "anom_mean"):
    SEC[c] = ("sig", SG[c].values)

# ---- build per dataset ----
rows = []
for tag in sorted(PT.dataset.unique()):
    mp = PT[PT.dataset == tag].reset_index(drop=True)
    z = np.load(O / f"ts_{tag}.npz")
    sel = np.load(O / f"clean_{tag}.npz")["sel"]
    meta = pd.read_parquet(O / f"meta_{tag}.parquet")
    assert (meta.pid.values[sel] == mp.pid.values).all()
    sec = z["L_sec"][sel]; dfoot = z["L_d_foot"][sel]; dcent = z["L_d_cent"][sel]
    along = z["L_along"][sel]; cross_l = z["L_cross"][sel]
    w = np.exp(-(dfoot / SIGMA) ** 2)
    w = w / np.maximum(w.sum(1, keepdims=True), 1e-9)
    o = np.argsort(dfoot, axis=1)  # K links are already sorted by footprint distance
    F = pd.DataFrame(index=mp.index)
    F["link_d0"] = dfoot[:, 0]; F["link_dmean"] = dfoot.mean(1); F["link_dcent0"] = dcent[:, 0]
    F["link_along0"] = along[:, 0]; F["link_along_absmean"] = np.abs(along).mean(1)
    F["w_eff_sections"] = 1.0 / (w ** 2).sum(1)
    for name, (grp, v) in SEC.items():
        vk = v[sec]
        F[name + "|nn"] = vk[:, 0]
        ok = ~np.isnan(vk)
        ww = np.where(ok, w, 0.0)
        F[name + "|kw"] = (np.where(ok, vk, 0) * ww).sum(1) / np.where(ww.sum(1) > 0, ww.sum(1), np.nan)
    # profile-bin values at the point's own lateral position, in each linked section's frame
    for s in ("ahn6", "mls"):
        T = prof[s]
        for ch_name, short in (("z_median", "zbin"), ("roughness_m_r050cm_median", "roughbin"), ("planarity_r050cm_median", "planbin")):
            if ch_name not in chan:
                continue
            ci = chan.index(ch_name)
            b = np.floor((cross_l + 7.5) / 0.25).astype(int)
            valid = (b >= 0) & (b < 60)
            val = np.full(sec.shape, np.nan)
            val[valid] = T[sec[valid], b[valid], ci]
            if short == "zbin":  # relative to the section's median height so it does not carry the embankment elevation
                zc = np.nanmedian(T[:, :, ci], axis=1)[sec]
                val = val - zc
            ok = ~np.isnan(val)
            ww = np.where(ok, w, 0.0)
            F[f"{s}_{short}|kw"] = (np.where(ok, val, 0) * ww).sum(1) / np.where(ww.sum(1) > 0, ww.sum(1), np.nan)
            F[f"{s}_{short}|nn"] = val[:, 0]
    F["dataset"] = tag
    rows.append(F)

F = pd.concat(rows, ignore_index=True)
D = pd.concat([PT.reset_index(drop=True), F.drop(columns="dataset")], axis=1)
# height of the PS above the ground at its location (EGMS height vs AHN6 surface)
D["h_above_ground"] = D["height"] - D["ahn6_z_median|kw"]
D["track"] = D.dataset.str[:12]
D["period"] = D.dataset.str[13:]
D["cross_side"] = np.sign(D.cross)
D["abs_cross"] = D.absdist
D["trend_abs"] = D.trend.abs()
D.to_parquet(O / "points_features.parquet")

groups = {"geom": ["chainage", "cross", "abs_cross", "height", "h_above_ground", "link_d0", "link_dmean", "link_dcent0",
                   "link_along0", "link_along_absmean", "w_eff_sections", "inc", "los_up", "coh", "ampdisp", "rmse"]}
for c in D.columns:
    if "|" in c:
        name = c.split("|")[0]
        g = SEC[name][0] if name in SEC else ("ahn" if name.startswith("ahn6_") else "mls")
        groups.setdefault(g, []).append(c)
json.dump(groups, open(O / "feature_groups.json", "w"), indent=1)
print(D.shape, {k: len(v) for k, v in groups.items()})
print("h_above_ground median per dataset:\n", D.groupby("dataset").h_above_ground.median().round(2).to_string())
print("n valid zbin (|cross|<=7.5):", int(D["ahn6_zbin|kw"].notna().sum()), "of", len(D))
print("link_d0 quantiles:", D.link_d0.quantile([.5, .9, .99]).round(2).tolist())
