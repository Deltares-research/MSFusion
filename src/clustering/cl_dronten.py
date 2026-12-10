"""Dronten: same workflow as Deventer (clean -> robust scale -> equal sensor weight -> PCA -> k-means/outliers -> contiguity -> validation).
Sensors: AHN4, AHN5, MLS, Environment (no heli, no AHN6). InSAR is only used for validation."""
import re
import numpy as np, pandas as pd, pyogrio
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, HDBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, adjusted_rand_score
from scipy.stats import kruskal
from src.common.cl_common import *

style()
SITE = "dronten"
P = r"P:\11212716-011-et-ms-fusion\2.Dronten_railway_data\Dronten_ET_fusion.gpkg"
G = pyogrio.read_dataframe(P, read_geometry=True)
G = G.sort_values("chainage_m").reset_index(drop=True)
ids = G[["section_id", "chainage_m"]]
ch = ids.chainage_m.values
INS = [c for c in G.columns if c.startswith("insar_")]
raw = pd.DataFrame(G.drop(columns=["geometry"]))
raw = raw[[c for c in raw.columns if not c.startswith("insar_") and sensor_of(c) is not None]]
raw = raw.select_dtypes("number")
F, log = clean_features(raw)
if "CHANGE" in RUN_TAG or "NOISE" in RUN_TAG:   # epoch differences only (AHN5-AHN4 and MLS-AHN5 heights), optionally with environment
    chg = pd.DataFrame({
        "ahn5_chg_z_median": G.ahn5_z_median - G.ahn4_z_median, "ahn5_chg_z_p10": G.ahn5_z_p10 - G.ahn4_z_p10,
        "ahn5_chg_z_p90": G.ahn5_z_p90 - G.ahn4_z_p90,
        "ahn5_chg_resid_r100": G.ahn5_signed_plane_residual_m_r100cm_median - G.ahn4_signed_plane_residual_m_r100cm_median,
        "mls_chg_z_median": G.mls_z_median - G.ahn5_z_median, "mls_chg_z_p10": G.mls_z_p10 - G.ahn5_z_p10,
        "mls_chg_z_p90": G.mls_z_p90 - G.ahn5_z_p90})
    if "NOISE" in RUN_TAG:   # change below the 5 cm floor counts as no change; jumps capped at 0.5 m
        chg = chg.fillna(0.0)
        chg = np.sign(chg) * np.clip(chg.abs() - 0.05, 0, 0.5)
    env_cols = [c for c in F.columns if sensor_of(c) == "Environment"] if "ENV" in RUN_TAG else []
    F = pd.concat([chg, F[env_cols]], axis=1)
if "SUB" in RUN_TAG:   # CPT/borehole features as an extra group (see sub_features.py)
    from src.clustering.sub_features import sub_features
    F = pd.concat([F, sub_features("dronten", ch)], axis=1)
print("features:", raw.shape[1], "->", F.shape[1], {s: sum(sensor_of(c) == s for c in F) for s in ["AHN4", "AHN5", "MLS", "Environment", "Subsurface"]})
F.assign(chainage_m=ch).to_csv(WORK / "cl_features_dronten.csv", index=False)
src = np.array([sensor_of(c) for c in F])
Xi = smooth_features(F.fillna(F.median()))


def robust_scale(D, clip=5.0):
    return ((D - D.mean()) / D.std(ddof=0).replace(0, np.nan)).fillna(0)   # simple standardisation


Zs = robust_scale(Xi)
S = Zs.copy()
for g in np.unique(src):
    m = src == g
    S.loc[:, m] = Zs.loc[:, m] * np.sqrt({"Environment": 0.1, "Subsurface": 0.25}.get(g, 1.0) / m.sum())
pca = PCA().fit(S)
Zall = pca.transform(S)
cum = np.cumsum(pca.explained_variance_ratio_)
n90 = int(np.searchsorted(cum, .9) + 1)
print("PCs for 80/90/95%:", [int(np.searchsorted(cum, t) + 1) for t in (.8, .9, .95)], "PC1-3:", pca.explained_variance_ratio_[:3].round(3))

# ---- Figure 04: PCA
load = pd.DataFrame(pca.components_[:4].T, index=F.columns)
fig, ax = plt.subplots(1, 3, figsize=(19, 6))
ax[0].plot(range(1, min(30, len(cum)) + 1), cum[:30] * 100, "o-"); ax[0].axhline(90, color="crimson", ls="--", lw=1)
ax[0].set_xlabel("number of principal components"); ax[0].set_ylabel("cumulative variance explained (%)"); ax[0].set_title(f"A. {n90} components give 90%")
w = np.arange(4); bottom = np.zeros(4)
for s_ in ["AHN4", "AHN5", "MLS", "Environment", "Subsurface"]:
    v = (load[[sensor_of(c) == s_ for c in load.index]] ** 2).sum().values
    ax[1].bar(w, v, bottom=bottom, color=GROUP_COL.get(s_, "#17becf"), label=s_); bottom += v
ax[1].set_xticks(w); ax[1].set_xticklabels([f"PC{i+1}\n({pca.explained_variance_ratio_[i]*100:.0f}%)" for i in w])
ax[1].set_ylabel("share of squared loading"); ax[1].set_title("B. Which sensor drives each component"); ax[1].legend()
sc_ = ax[2].scatter(Zall[:, 0], Zall[:, 1], c=ch, s=8, cmap="viridis"); plt.colorbar(sc_, ax=ax[2], label="chainage (m)")
ax[2].set_xlabel("PC1"); ax[2].set_ylabel("PC2"); ax[2].set_title("C. Sections in PC1-PC2 space")
fig.tight_layout(rect=(0, 0.07, 1, 0.94))
savefig(fig, SITE, "04_pca", "Dronten PCA: the same recipe as Deventer, on AHN4, AHN5 and MLS",
        f"{F.shape[1]} cleaned features from {len(F)} sections (raw preprocessing, equal weight per sensor, Environment 10%). InSAR not used. AHN5 is a repeat of AHN4, so these two sensors are expected to agree strongly.")

# ---- Figure 05/06: k + clusters
NPC = 15
Z = Zall[:, :NPC]
rng = np.random.default_rng(0)
KS = list(range(2, 11))
rows = []
for k in KS:
    km = KMeans(k, n_init=10, random_state=0).fit(Z)
    aris = [adjusted_rand_score(km.labels_, KMeans(k, n_init=3, random_state=b).fit(Z[(i := rng.choice(len(Z), len(Z)))]).predict(Z)) for b in range(20)]
    rows.append((k, silhouette_score(Z, km.labels_), GaussianMixture(k, covariance_type="diag", n_init=3, random_state=0).fit(Z).bic(Z), np.mean(aris)))
R = pd.DataFrame(rows, columns=["k", "silhouette", "bic", "stability"]); print(R.round(3).to_string(index=False))
K = int(R[R.k >= 3].sort_values("stability").iloc[-1].k)
print("chosen k", K)
km = KMeans(K, n_init=20, random_state=0).fit(Z)
order = np.argsort(-np.bincount(km.labels_)); lab = np.array([{o: n for n, o in enumerate(order)}[l] for l in km.labels_])
gm = GaussianMixture(K, covariance_type="diag", n_init=5, random_state=0).fit(Z); ll = gm.score_samples(Z)
hdb = HDBSCAN(min_cluster_size=15, min_samples=8).fit(Z)
outlier = (hdb.labels_ == -1) & (ll < np.percentile(ll, 5))
print("sizes", np.bincount(lab), "outliers", outlier.sum(), "ARI kmeans-GMM", round(adjusted_rand_score(lab, gm.predict(Z)), 3))
out = ids.copy(); out["cluster"] = lab + 1; out["hdbscan"] = hdb.labels_; out["loglik"] = ll; out["outlier_both"] = outlier
out.to_csv(WORK / "clusters_dronten.csv", index=False)
L = np.where(outlier, 0, lab + 1)   # 0 = outlier
groups = list(range(1, K + 1)) + [0]
COL = {**{i + 1: plt.cm.tab10(i) for i in range(K)}, 0: "#222222"}
tick = [f"C{g}" if g else "Out" for g in groups]

fig, ax = plt.subplots(1, 4, figsize=(21, 5.8))
for a, col, t in zip(ax[:3], ["silhouette", "bic", "stability"], ["A. Separation (silhouette)", "B. Fit (BIC, lower = better)", "C. Reproducibility (bootstrap ARI)"]):
    a.plot(R.k, R[col], "o-"); a.axvline(K, color="crimson", ls="--", lw=1); a.set_title(t); a.set_xlabel("number of clusters k")
for g in groups:
    m = L == g
    ax[3].scatter(Zall[m, 0], Zall[m, 1], s=9 if g else 40, color=COL[g] if g else "none", edgecolors="none" if g else "k", label=(f"C{g} (n={m.sum()})" if g else f"outliers (n={m.sum()})"))
ax[3].legend(fontsize=8, markerscale=1.5); ax[3].set_xlabel("PC1"); ax[3].set_ylabel("PC2"); ax[3].set_title(f"D. Clusters in PC space (k={K})")
fig.tight_layout(rect=(0, 0.07, 1, 0.94))
savefig(fig, SITE, "06_clusters", f"Dronten: {K} section types and {outlier.sum()} outliers",
        f"K-means on the first {NPC} PCs; k = most reproducible choice with k>=3 (red dashed). Outliers = HDBSCAN noise AND lowest 5% GMM likelihood. Clusters are numbered by size.")

# ---- Figure 07: profiles
Zc = Zs.copy()
prof = pd.DataFrame({g: Zc[L == g].mean() for g in groups})
top = []
for g in groups:
    top += list(prof[g].abs().sort_values(ascending=False).index[:4])
top = list(dict.fromkeys(top))
top += [f for f in prof.index if f.startswith("sub_") and f not in top]    # always show the subsurface rows when they are inputs
fig, ax = plt.subplots(1, 2, figsize=(18, 0.32 * len(top) + 3.5), gridspec_kw={"width_ratios": [3, 1.3]})
a = ax[0]; M = prof.loc[top].values
im = a.imshow(M, aspect="auto", cmap="RdBu_r", vmin=-3, vmax=3)
a.set_yticks(range(len(top))); a.set_yticklabels(top, fontsize=9)
for t, c in zip(a.get_yticklabels(), top):
    t.set_color(GROUP_COL.get(sensor_of(c), "#17becf"))
a.set_xticks(range(len(groups))); a.set_xticklabels([f"{tk}\nn={(L==g).sum()}" for tk, g in zip(tick, groups)]); a.xaxis.tick_top()
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        a.text(j, i, f"{M[i, j]:.1f}", ha="center", va="center", fontsize=8)
fig.colorbar(im, ax=a, fraction=0.03, label="mean z-score (red = higher than typical)")
a.set_title("A. What makes each cluster different (4 most distinctive features each)", pad=40)
facts = pd.DataFrame({"cluster": tick, "n": [(L == g).sum() for g in groups],
                      "chainage\n(m)": [f"{ch[L==g].min():.0f}-{ch[L==g].max():.0f}" for g in groups],
                      "AHN5 z\n(m)": [f"{G.ahn5_z_median[L==g].median():.1f}" for g in groups],
                      "GLG": [f"{G.env_glg_center[L==g].median():.1f}" for g in groups],
                      "soil 5 m\nclass 3": [f"{(G.env_soil_5m_dominant[L==g]==3).mean()*100:.0f}%" for g in groups]})
if "sub_soft_frac_0_2m" in F:
    facts["soft soil\n0-2 m"] = [("-" if np.isnan(F.sub_soft_frac_0_2m.values[L==g]).all() else f"{np.nanmean(F.sub_soft_frac_0_2m.values[L==g]):.2f}") for g in groups]
ax[1].axis("off"); tb = ax[1].table(cellText=facts.values, colLabels=facts.columns, loc="upper center", cellLoc="center"); tb.auto_set_font_size(False); tb.set_fontsize(10); tb.auto_set_column_width(list(range(facts.shape[1]))); tb.scale(1.0, 2.6)
ax[1].set_title("B. Key facts per cluster")
fig.tight_layout(rect=(0, 0.04, 1, 0.94))
savefig(fig, SITE, "07_cluster_profiles", "Dronten: what each section type looks like",
        "Each column is a cluster; each row a feature (label colour = sensor). Red = higher than the typical section. Cluster numbers are by size; names are left for interpretation of the profile.")

# ---- Figure 08: track view
fig = plt.figure(figsize=(18, 9)); gs = fig.add_gridspec(2, 1, height_ratios=[1, 2.3], hspace=0.4)
a = fig.add_subplot(gs[0])
for g in groups:
    a.vlines(ch[L == g], 0, 1, color=COL[g], lw=2.5)
a.set_yticks([]); a.set_xlabel("chainage (m)"); a.set_title("A. Section type along the track"); a.set_xlim(ch.min(), ch.max())
a.legend(handles=[Patch(color=COL[g], label=(f"C{g}" if g else "Outlier")) for g in groups], ncol=K + 1, loc="upper center", bbox_to_anchor=(0.5, -0.5))
a = fig.add_subplot(gs[1])
for g in groups:
    for geom in G.geometry[L == g]:
        x, y = geom.xy; a.plot(x, y, color=COL[g], lw=3)
a.set_aspect("equal"); a.set_title("B. Map of the sections (RD New)"); a.set_xlabel("RD x (m)"); a.set_ylabel("RD y (m)")
savefig(fig, SITE, "08_track_view", "Dronten: where the section types occur")

# ---- Figure 09: contiguity
def runs(l):
    b = np.flatnonzero(np.diff(l) != 0) + 1
    return np.array([len(s) for s in np.split(l, b)])


obs = (L[1:] == L[:-1]).mean()
shuf = [(lambda p: (p[1:] == p[:-1]).mean())(rng.permutation(L)) for _ in range(500)]
ro = runs(L); rs = np.concatenate([runs(rng.permutation(L)) for _ in range(50)])
print(f"contiguity: observed {obs:.3f}, shuffled {np.mean(shuf):.3f}; runs {len(ro)} vs {len(rs)/50:.0f}; longest {ro.max()} sections ({ro.max()*5} m)")
fig, ax = plt.subplots(1, 2, figsize=(15, 5.2))
ax[0].hist(shuf, bins=30, color="#bbb", label="shuffled"); ax[0].axvline(obs, color="crimson", lw=3, label=f"observed = {obs:.2f}")
ax[0].set_xlabel("fraction of neighbouring sections in the same cluster"); ax[0].set_ylabel("number of shuffles"); ax[0].legend(); ax[0].set_title("A. Neighbours share their cluster")
bins = np.unique(np.round(np.logspace(0, np.log10(ro.max() + 1), 14)))
ax[1].hist(rs, bins=bins, weights=np.full(len(rs), 1 / 50), color="#bbb", label="shuffled (mean)"); ax[1].hist(ro, bins=bins, color="crimson", alpha=0.6, label="observed")
ax[1].set_xscale("log"); ax[1].set_yscale("log"); ax[1].set_xlabel("run length (consecutive sections, 1 = 5 m)"); ax[1].set_ylabel("number of runs"); ax[1].legend(); ax[1].set_title("B. Runs are longer than by chance")
fig.tight_layout(rect=(0, 0.07, 1, 0.94))
savefig(fig, SITE, "09_contiguity", f"Dronten: {obs*100:.0f}% of neighbouring sections share a cluster",
        "Position was never used in the clustering; this shows that the clusters follow continuous track conditions, not what causes them.")

# ---- Figure 10: InSAR validation
stems = sorted({re.sub(r"_(n_points|n_velocity_valid|median_distance_m|velocity_\w+)$", "", c) for c in INS})
shifts = rng.integers(30, len(L) - 30, 300)


def eta2(v, l):
    ok = np.isfinite(v); v, l = v[ok], l[ok]
    return sum((l == g).sum() * (v[l == g].mean() - v.mean()) ** 2 for g in np.unique(l)) / ((v - v.mean()) ** 2).sum()


def short(s):
    m = re.match(r"insar_(\d+)_(\d+)_(IW\d)_VV_(\d{4})_(\d{4})", s); return f"track {m[1]}/{m[2]}, {m[4]}-{m[5]}"


def violin(a, v):
    data = [v[(L == g) & np.isfinite(v)] for g in groups]
    ok = [len(d) > 2 for d in data]
    vp = a.violinplot([d if o else [0] for d, o in zip(data, ok)], positions=range(len(groups)), showextrema=False, widths=0.9)
    for b, g, o in zip(vp["bodies"], groups, ok):
        b.set_facecolor(COL[g]); b.set_alpha(0.35 if o else 0)
    a.boxplot(data, positions=range(len(groups)), widths=0.22, showfliers=False, patch_artist=True, boxprops=dict(facecolor="white"), medianprops=dict(color="k", lw=2))
    a.set_xticks(range(len(groups))); a.set_xticklabels([f"{t}\nn={len(d)}" for t, d in zip(tick, data)], fontsize=8)
    return data


res = []
fig, axs = plt.subplots(2, 4, figsize=(20, 9), sharey=True)
for a, s in zip(axs.ravel(), stems):
    v = G[f"{s}_velocity_median"].values; violin(a, v); a.axhline(0, color="grey", ls="--", lw=0.8)
    e = eta2(v, L); nl = np.array([eta2(v, np.roll(L, sh)) for sh in shifts])
    res.append((short(s), e, np.percentile(nl, 95)))
    a.set_title(f"{short(s)}\neta$^2$={e:.2f} (null95 {np.percentile(nl, 95):.2f})", fontsize=10)
axs[0, 0].set_ylim(*np.nanpercentile(G[[f"{s}_velocity_median" for s in stems]].values, [0.5, 99.5]))
axs[0, 0].set_ylabel("InSAR velocity (mm/yr)"); axs[1, 0].set_ylabel("InSAR velocity (mm/yr)")
fig.tight_layout(rect=(0, 0.06, 1, 0.94))
RR = pd.DataFrame(res, columns=["source", "eta2", "null95"]); RR["above"] = RR.eta2 > RR.null95; print(RR.round(3).to_string(index=False))
savefig(fig, SITE, "10_validation_insar", "Dronten: InSAR velocity per section type",
        "Violin = distribution of each section's median InSAR velocity per cluster; box = quartiles; dashed = 0. eta$^2$ = variance explained by cluster vs the 95th percentile of a circular-shift null. InSAR was not used for clustering.")
RR.to_csv(WORK / "cl_validation_insar_dronten.csv", index=False)

# ---- Figure 10b: env + change
G["dz_ahn"] = G.ahn5_z_median - G.ahn4_z_median
G["dz_mls_ahn5"] = G.mls_z_median - G.ahn5_z_median
V = {"GLG centre (m)": G.env_glg_center.values, "Soil 5 m: class 3 (%)": (G.env_soil_5m_dominant == 3).astype(float).values * 100,
     "AHN4 to AHN5 change (m)": G.dz_ahn.values, "MLS minus AHN5 height (m)": G.dz_mls_ahn5.values}
fig, axs = plt.subplots(1, 4, figsize=(21, 5.2)); rows = []
for a, (n, v) in zip(axs, V.items()):
    d = violin(a, v); e = eta2(v, L); nl = np.array([eta2(v, np.roll(L, sh)) for sh in shifts])
    a.set_title(f"{n}\neta$^2$={e:.2f} (null95 {np.percentile(nl, 95):.2f})", fontsize=11); rows.append((n, e, np.percentile(nl, 95)))
    lo, hi = np.nanpercentile(v, [1, 99]); a.set_ylim(lo - 0.1 * (hi - lo), hi + 0.1 * (hi - lo))
fig.tight_layout(rect=(0, 0.07, 1, 0.92)); print(pd.DataFrame(rows, columns=["var", "eta2", "null95"]).round(3).to_string(index=False))
savefig(fig, SITE, "10b_validation_env_change", "Dronten: groundwater, soil and height change per section type",
        "Violin + box per cluster; eta$^2$ vs circular-shift null (95th percentile). GLG and soil were weak inputs (10% weight), so their separation is partly built in.")
np.save(WORK / "dronten_cum_var.npy", cum)
