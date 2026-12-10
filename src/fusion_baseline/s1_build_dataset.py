"""Step 1: QA, targets and feature build.
Outputs (work/): sections_features.csv, targets.csv, qa_report.txt, profile tensors (npz).
"""
from pathlib import Path
import numpy as np, pandas as pd

D = Path(r"P:\11212716-011-et-ms-fusion\1.Deventer_railway_data")
W = Path(__file__).resolve().parents[2] / "work"
W.mkdir(exist_ok=True)
SRC = ["ahn4", "ahn6", "mls"]
rep = []

sec = pd.read_csv(D / "Deventer_ET_sections.csv")
prof = pd.read_csv(D / "Deventer_ET_profiles.csv.gz")
ins = pd.read_csv(D / "Deventer_ET_insar_sections.csv")
sec = sec.sort_values("chainage_m").reset_index(drop=True)
rep.append(f"sections {sec.shape}; profiles {prof.shape}; insar_sections {ins.shape}")

# ---- QA ----
rep.append("all-null columns: " + ", ".join(c for c in sec if sec[c].isna().all()))
gl = sec[[c for c in sec if c.startswith("env_glg")]]
rep.append(f"GLG missing sections: {int(sec.env_glg_min.isna().sum())}; contiguous gaps (chainage): "
           + str(sec.loc[sec.env_glg_min.isna(), "chainage_m"].agg(["min", "max"]).tolist()))
rep.append("MLS missing chainage: " + str(sec.loc[sec.mls_n_points.isna(), "chainage_m"].tolist()))
rep.append("Datum offset MLS - AHN6 z_median (median, std): "
           f"{(sec.mls_z_median - sec.ahn6_z_median).median():.3f}, {(sec.mls_z_median - sec.ahn6_z_median).std():.3f}")
rep.append("AHN6 - AHN4 z_median (median, std, p1, p99): "
           + ", ".join(f"{v:.3f}" for v in [(sec.ahn6_z_median - sec.ahn4_z_median).median(),
                                           (sec.ahn6_z_median - sec.ahn4_z_median).std(),
                                           (sec.ahn6_z_median - sec.ahn4_z_median).quantile(.01),
                                           (sec.ahn6_z_median - sec.ahn4_z_median).quantile(.99)]))
for s in ("ahn4", "ahn6", "mls"):
    n = sec[f"{s}_n_points"]
    rep.append(f"{s} n_points: median {n.median():.0f}, min {n.min():.0f}, max {n.max():.0f}")
# InSAR sanity
v = ins[(ins.window_m == 20) & (ins.corridor_m == 15)]
rep.append(f"InSAR rows (20m/15m): {len(v)}; with valid velocity: {int(v.velocity_median.notna().sum())}; "
           f"velocity_median range {v.velocity_median.min():.1f}..{v.velocity_median.max():.1f}")
rep.append("Section-level duplicate env values (n unique GLG centre / 1314): "
           f"{sec.env_glg_center.nunique()}")

# ---- Targets ----
def consensus(df, tag):
    df = df[df.n_velocity_valid > 0].copy()
    # remove per-dataset mean so track-specific LOS offsets do not dominate
    df["v_c"] = df.velocity_median - df.groupby("egms_dataset").velocity_median.transform("median")
    df["w"] = df.n_velocity_valid
    grp = df.groupby("section_id")
    out = pd.DataFrame({
        f"insar_{tag}_vel": grp.apply(lambda d: np.average(d.velocity_median, weights=d.w), include_groups=False),
        f"insar_{tag}_vel_c": grp.apply(lambda d: np.average(d.v_c, weights=d.w), include_groups=False),
        f"insar_{tag}_npts": grp.w.sum(),
        f"insar_{tag}_ntracks": grp.egms_dataset.nunique(),
    })
    return out

tg = pd.DataFrame({"section_id": sec.section_id})
for per, tag in (("2019-2023", "p1"), ("2020-2024", "p2")):
    sub = v[v.observation_period == per]
    tg = tg.merge(consensus(sub, tag), left_on="section_id", right_index=True, how="left")
tg["insar_vel"] = tg[["insar_p1_vel_c", "insar_p2_vel_c"]].mean(axis=1)
tg["insar_npts"] = tg[["insar_p1_npts", "insar_p2_npts"]].mean(axis=1)
tg["ahn_dz"] = sec.ahn6_z_median - sec.ahn4_z_median
tg["chainage_m"] = sec.chainage_m
rep.append(f"targets: insar_vel available {int(tg.insar_vel.notna().sum())}/{len(tg)}; "
           f"p1-p2 corr {tg[['insar_p1_vel_c','insar_p2_vel_c']].corr().iloc[0,1]:.2f}")
tg.to_csv(W / "targets.csv", index=False)

# ---- Profile tensors ----
NB = 60
mid = np.sort(prof.cross_bin_mid_m.unique())
sid = {s: i for i, s in enumerate(sec.section_id)}
tensors = {}
chan = ["z_median", "n_points", "roughness_m_r050cm_median", "planarity_r050cm_median", "linearity_r050cm_median",
        "verticality_r050cm_median", "surface_variation_r050cm_median", "signed_plane_residual_m_r050cm_median",
        "intensity_median"]
for s in SRC:
    p = prof[prof.source == s.upper()]
    T = np.full((len(sec), NB, len(chan)), np.nan, dtype="float32")
    ii = p.section_id.map(sid).values
    T[ii, p.cross_bin.values] = p[chan].values
    tensors[s] = T
np.savez_compressed(W / "profile_tensors.npz", chan=np.array(chan), mid=mid, **tensors)
rep.append(f"profile tensors: {NB} bins x {len(chan)} channels; fill (z): "
           + ", ".join(f"{s}={np.isfinite(tensors[s][:,:,0]).mean():.2f}" for s in SRC))

# ---- Profile-shape features (z relative to section centre; removes datum offsets) ----
def shape_feats(T, s):
    z, n, rough = T[:, :, 0], T[:, :, 1], T[:, :, 2]
    m = np.abs(mid)
    centre = np.nanmedian(z[:, m <= 1.0], axis=1)
    zr = z - centre[:, None]
    f = pd.DataFrame(index=range(len(T)))
    for name, sel in (("core", m <= 2.5), ("mid", (m > 2.5) & (m <= 5)), ("outer", m > 5)):
        f[f"{s}_zrel_{name}"] = np.nanmedian(zr[:, sel], axis=1)
        f[f"{s}_rough_{name}"] = np.nanmedian(rough[:, sel], axis=1)
        f[f"{s}_dens_{name}"] = np.nanmean(n[:, sel], axis=1)
    L, R = mid < 0, mid > 0
    f[f"{s}_zrel_asym"] = np.nanmedian(zr[:, R], axis=1) - np.nanmedian(zr[:, L], axis=1)
    f[f"{s}_zrel_min_outer"] = np.nanmin(np.where(m > 3, zr, np.nan), axis=1)
    f[f"{s}_zrel_max_outer"] = np.nanmax(np.where(m > 3, zr, np.nan), axis=1)
    f[f"{s}_crown_slope"] = np.nanmedian(zr[:, (m > 1) & (m <= 4)], axis=1) / 2.5
    f[f"{s}_planar_core"] = np.nanmedian(T[:, :, 3][:, m <= 2.5], axis=1)
    f[f"{s}_lin_outer"] = np.nanmedian(T[:, :, 4][:, m > 5], axis=1)
    f[f"{s}_empty_bins"] = np.isnan(z).mean(axis=1)
    return f

feats = pd.concat([shape_feats(tensors[s], s) for s in SRC], axis=1)
feats.insert(0, "section_id", sec.section_id)
feats.insert(1, "chainage_m", sec.chainage_m)
for n_ in ("zrel_core", "zrel_mid", "zrel_outer", "rough_core", "rough_outer", "zrel_asym"):
    feats[f"d_mls_ahn6_{n_}"] = feats[f"mls_{n_}"] - feats[f"ahn6_{n_}"]
    feats[f"d_ahn6_ahn4_{n_}"] = feats[f"ahn6_{n_}"] - feats[f"ahn4_{n_}"]

# ---- Section-level feature table ----
keep = [c for c in sec if c.startswith(("env_", "ahn4_", "ahn6_", "mls_")) and not c.endswith(("_source", "red_median", "green_median", "blue_median"))]
keep = [c for c in keep if not c.startswith(("env_soil_5m_left", "env_soil_5m_right", "env_soil_5m_center", "env_soil_12m_left",
                                             "env_soil_12m_right", "env_soil_12m_center"))]
out = pd.concat([sec[["section_id", "chainage_m"]], sec[keep].reset_index(drop=True),
                 feats.drop(columns=["section_id", "chainage_m"])], axis=1)
out["ahn_dz_core"] = feats["d_ahn6_ahn4_zrel_core"]
out.to_csv(W / "sections_features.csv", index=False)
rep.append(f"sections_features: {out.shape}; NaN share overall {out.isna().mean().mean():.3f}")
(W / "qa_report.txt").write_text("\n".join(rep), encoding="utf-8")
print("\n".join(rep))
