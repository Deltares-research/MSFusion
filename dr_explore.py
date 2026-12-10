"""Dronten step 1: section-level exploration (AHN4 vs AHN5 change, MLS, section InSAR velocities vs features)."""
from pathlib import Path
import numpy as np, pandas as pd, geopandas as gpd
from scipy.stats import spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

P = Path(r"P:\11212716-011-et-ms-fusion\2.Dronten_railway_data")
FIG = Path(__file__).parent / "outputs"
S = pd.read_csv(P / r"Dronten_ET_sections.csv").sort_values("chainage_m").reset_index(drop=True)
g = gpd.read_file(P / "Dronten_ET_fusion.gpkg").sort_values("chainage_m").reset_index(drop=True)
Q = pd.read_csv(P / "Dronten_ET_insar_points.csv.gz", usecols=["pid", "x_rd_m", "y_rd_m", "chainage_m", "cross_track_m",
                "track_identifier", "observation_period", "mean_velocity", "temporal_coherence"])
ch = S.chainage_m.values

# ---- AHN4 -> AHN5 change, MLS vs AHN
S["dz_ahn"] = S.ahn5_z_median - S.ahn4_z_median
S["dz_ahn_p10"] = S.ahn5_z_p10 - S.ahn4_z_p10
S["dz_ahn_p90"] = S.ahn5_z_p90 - S.ahn4_z_p90
S["dz_mls_ahn5"] = S.mls_z_median - S.ahn5_z_median
print("AHN5-AHN4 median dz (cm): mean %.1f sd %.1f p1/p99 %.1f/%.1f" % (
    100 * S.dz_ahn.mean(), 100 * S.dz_ahn.std(), *100 * S.dz_ahn.quantile([.01, .99])))
print("MLS z_median - AHN5 z_median:", S.dz_mls_ahn5.describe().round(2).to_dict())

vel = [c for c in S.columns if c.endswith("velocity_median") and c.startswith("insar")]
short = lambda c: c.replace("insar_", "").replace("_VV", "").replace("_velocity_median", "")
V = S[vel].rename(columns=short)
S["insar_mean"] = V.mean(1)

# ---- Fig 1: overview along chainage
fig, ax = plt.subplots(5, 1, figsize=(18, 14), sharex=True)
ax[0].plot(ch, S.ahn4_z_median, label="AHN4"); ax[0].plot(ch, S.ahn5_z_median, label="AHN5"); ax[0].legend(); ax[0].set_ylabel("z median (m)")
ax[1].plot(ch, 100 * S.dz_ahn, color="crimson", label="median"); ax[1].plot(ch, 100 * S.dz_ahn_p10, lw=0.6, label="p10"); ax[1].plot(ch, 100 * S.dz_ahn_p90, lw=0.6, label="p90")
ax[1].axhline(100 * S.dz_ahn.median(), color="k", lw=0.5); ax[1].set_ylabel("AHN5 - AHN4 (cm)"); ax[1].legend(fontsize=7)
ax[2].plot(ch, S.mls_z_median - S.ahn5_z_median, color="green"); ax[2].set_ylabel("MLS - AHN5 z (m)")
ax[3].plot(ch, S.env_glg_center, color="teal"); ax[3].set_ylabel("GLG")
for c in V:
    ax[4].plot(ch, V[c], lw=0.6, label=c)
ax[4].plot(ch, S.insar_mean, "k", lw=1.5, label="mean"); ax[4].set_ylabel("section InSAR vel. (mm/yr)"); ax[4].legend(fontsize=6, ncol=4)
ax[4].set_xlabel("chainage (m)")
plt.tight_layout(); plt.savefig(FIG / "40_dronten_overview.png", dpi=100); plt.close()

# ---- Fig 2: map of the track + InSAR points + dz
fig, ax = plt.subplots(1, 2, figsize=(18, 8))
q = Q[Q.temporal_coherence >= 0.6]
sc = ax[0].scatter(q.x_rd_m, q.y_rd_m, c=q.mean_velocity, s=4, cmap="RdBu", vmin=-5, vmax=5)
g.plot(ax=ax[0], color="k", lw=0.4); ax[0].set_aspect("equal"); ax[0].set_title("EGMS points (mean velocity mm/yr, coh>=0.6) and sections")
plt.colorbar(sc, ax=ax[0], shrink=0.6)
g["dz_cm"] = 100 * S.dz_ahn.values
g.plot(column="dz_cm", ax=ax[1], cmap="RdBu", vmin=-6, vmax=-2.5, lw=2, legend=True, legend_kwds={"shrink": 0.6})
ax[1].set_aspect("equal"); ax[1].set_title("AHN5 - AHN4 median z (cm)")
plt.tight_layout(); plt.savefig(FIG / "41_dronten_map.png", dpi=100); plt.close()

# ---- Fig 3: InSAR source agreement + correlation with features
feat_cols = [c for c in S.columns if c.startswith(("ahn5_", "mls_", "env_glg", "dz_")) and S[c].nunique() > 5 and
             S[c].notna().mean() > 0.9 and not c.endswith(("_n_points", "_n_valid"))]
rows = []
for f in feat_cols:
    for c in V:
        ok = S[f].notna() & V[c].notna()
        r = spearmanr(S.loc[ok, f], V.loc[ok, c])[0]
        rows.append((f, c, r))
R = pd.DataFrame(rows, columns=["feat", "src", "rho"]).pivot(index="feat", columns="src", values="rho")
R["mean_abs"] = R.abs().mean(1)
R = R.sort_values("mean_abs", ascending=False)
R.to_csv(Path(__file__).parent / "work" / "dronten_section_insar_corr.csv")
print("source-source rho:\n", V.corr(method="spearman").round(2).to_string())
print("top features by mean |rho| with section InSAR:\n", R.head(12)["mean_abs"].round(2).to_string())
print("null |rho| ~", round(0.8 / np.sqrt(len(S)), 3))

fig, ax = plt.subplots(1, 2, figsize=(18, 8), gridspec_kw={"width_ratios": [1, 1.4]})
cm = V.corr(method="spearman")
im = ax[0].imshow(cm, vmin=-1, vmax=1, cmap="RdBu_r"); ax[0].set_xticks(range(8)); ax[0].set_yticks(range(8))
ax[0].set_xticklabels(cm.columns, rotation=60, ha="right", fontsize=7); ax[0].set_yticklabels(cm.index, fontsize=7)
for i in range(8):
    for j in range(8):
        ax[0].text(j, i, f"{cm.values[i, j]:.2f}", ha="center", va="center", fontsize=7)
ax[0].set_title("Agreement between the 8 InSAR sources (Spearman, section velocity)")
T = R.drop(columns="mean_abs").head(25)
im = ax[1].imshow(T.values, vmin=-0.5, vmax=0.5, cmap="RdBu_r", aspect="auto")
ax[1].set_xticks(range(8)); ax[1].set_xticklabels(T.columns, rotation=60, ha="right", fontsize=7)
ax[1].set_yticks(range(len(T))); ax[1].set_yticklabels(T.index, fontsize=7)
ax[1].set_title("Top-25 features vs section InSAR velocity (Spearman)")
plt.colorbar(im, ax=ax[1], shrink=0.6)
plt.tight_layout(); plt.savefig(FIG / "42_dronten_insar_vs_features.png", dpi=100); plt.close()

# ---- high-pass: remove the smooth along-track trend (running median, 41 sections = 205 m) to see local relations
def hp(x, w=41):
    return x - pd.Series(x).rolling(w, center=True, min_periods=10).median().values
Vh = V.apply(lambda c: hp(c.values))
rows = []
for f in feat_cols:
    fh = hp(S[f].values.astype(float))
    for c in V:
        ok = np.isfinite(fh) & Vh[c].notna().values
        rows.append((f, c, spearmanr(fh[ok], Vh[c].values[ok])[0]))
RH = pd.DataFrame(rows, columns=["feat", "src", "rho"]).pivot(index="feat", columns="src", values="rho")
RH["mean_abs"] = RH.abs().mean(1); RH["mean"] = RH.drop(columns="mean_abs").mean(1)
RH = RH.sort_values("mean_abs", ascending=False)
RH.to_csv(Path(__file__).parent / "work" / "dronten_section_insar_corr_highpass.csv")
print("HIGH-PASS top features:\n", RH.head(10)[["mean", "mean_abs"]].round(2).to_string())
print("HIGH-PASS source-source rho (mean of off-diagonals):", round(float(np.nanmean(Vh.corr(method='spearman').values[np.triu_indices(8, 1)])), 2))
mh = np.nanmean(Vh.values, axis=1)
fig, ax = plt.subplots(1, 3, figsize=(20, 6))
for a, f in zip(ax, ["dz_ahn", "env_glg_center", RH.index[0] if RH.index[0] != "dz_ahn" else RH.index[1]]):
    fh = hp(S[f].values.astype(float)); ok = np.isfinite(fh) & np.isfinite(mh)
    a.scatter(fh[ok], mh[ok], s=6, alpha=0.5); a.set_xlabel(f + " (high-passed)"); a.set_ylabel("mean section InSAR velocity (high-passed, mm/yr)")
    a.set_title(f"rho={spearmanr(fh[ok], mh[ok])[0]:.2f}")
plt.tight_layout(); plt.savefig(FIG / "43_dronten_highpass_scatter.png", dpi=100); plt.close()
