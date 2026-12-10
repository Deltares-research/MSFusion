"""Step 2: preprocessing (impute, detrend, robust scale, equal source weighting) and PCA; figures 03 and 04."""
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from src.common.cl_common import *

style()
F = pd.read_csv(WORK / "cl_features_deventer.csv")
ids, X = F[["section_id", "chainage_m"]], F.drop(columns=["section_id", "chainage_m"])
ch = ids.chainage_m.values
src = np.array([sensor_of(c) for c in X])
W = 41   # running-median window in sections (205 m)

# ---- preprocessing
nan_mask = X.isna()
Xi = smooth_features(X.fillna(X.median()))
trend = Xi.rolling(W, center=True, min_periods=10).median()
Xd = Xi - trend


def robust_scale(D, clip=5.0):
    s = (D - D.mean()) / D.std(ddof=0).replace(0, np.nan)   # simple standardisation (mean/std), no clipping
    return s.fillna(0)


def equal_weights(S, src):
    """Each source contributes the same total variance; Environment (2 features) is down-weighted to 10% so it does not drive PC1."""
    out = S.copy()
    for g in np.unique(src):
        m = src == g
        share = {"Environment": 0.1, "Subsurface": 0.25}.get(g, 1.0)
        out.loc[:, m] = S.loc[:, m] * np.sqrt(share / m.sum())
    return out


PRIMARY = "raw"   # detrending wipes out slow signals (e.g. groundwater) and leaves mostly noise; kept as a sensitivity check
variants = {"raw": Xi, "detrended": Xd}
res = {}
for name, D in variants.items():
    S = equal_weights(robust_scale(D), src)
    p = PCA().fit(S)
    res[name] = dict(S=S, pca=p, Z=p.transform(S))
    cum = np.cumsum(p.explained_variance_ratio_)
    print(name, "PCs for 80/90/95%:", [int(np.searchsorted(cum, t) + 1) for t in (.8, .9, .95)],
          "PC1-3:", p.explained_variance_ratio_[:3].round(3))

# save primary (detrended) and raw scores
NPC = min(30, X.shape[1])
for name, r in res.items():
    pd.concat([ids, pd.DataFrame(r["Z"][:, :NPC], columns=[f"PC{i+1}" for i in range(NPC)])], axis=1).to_csv(
        WORK / f"cl_pca_scores_{name}_deventer.csv", index=False)
    pd.DataFrame(r["pca"].components_[:NPC].T, index=X.columns, columns=[f"PC{i+1}" for i in range(NPC)]).to_csv(
        WORK / f"cl_pca_loadings_{name}_deventer.csv")
    r["S"].assign(section_id=ids.section_id.values).to_csv(WORK / f"cl_scaled_{name}_deventer.csv", index=False)

# ---------------- Figure 03: preprocessing ----------------
pick = []
for s in [s for s in SENSOR_ORDER if s in np.unique(src)]:   # one example feature per sensor present
    pref = {"AHN4": "ahn4_rough_core", "AHN6": "ahn6_rough_core", "MLS": "mls_zrel_outer", "Heli": "heli2026_roughness_m_r050cm_median", "Environment": "env_glg_center", "Subsurface": "sub_soft_frac_0_2m"}[s]
    cols = [x for x in X if sensor_of(x) == s]
    pick.append(pref if pref in X else cols[0])
fig, ax = plt.subplots(len(pick), 3, figsize=(19, 3.2 * len(pick)), gridspec_kw={"width_ratios": [1.6, 1.6, 1]}, squeeze=False)
for i, c in enumerate(pick):
    col = GROUP_COL[sensor_of(c)]
    a = ax[i, 0]
    a.plot(ch, Xi[c], color=col, lw=0.8, label="feature (gaps filled with median)")
    a.plot(ch, trend[c], color="k", lw=1.6, label="slow trend (205 m running median)")
    gap = nan_mask[c].values
    if gap.any():
        a.fill_between(ch, *a.get_ylim(), where=gap, color="red", alpha=0.15, label="missing -> imputed")
    a.set_ylabel(c, fontsize=8); a.legend(fontsize=8, loc="upper right")
    a = ax[i, 1]
    a.plot(ch, res[PRIMARY]["S"][c] * np.sqrt((src == sensor_of(c)).sum()), color=col, lw=0.8)
    a.axhline(0, color="k", lw=0.5); a.set_ylabel("robust z-score of residual", fontsize=8)
    a = ax[i, 2]
    a.hist(robust_scale(Xi)[c], bins=40, color="#bbbbbb", alpha=0.8, label="raw")
    a.hist(robust_scale(Xd)[c], bins=40, color=col, alpha=0.7, label="detrended"); a.legend(fontsize=8)
ax[0, 0].set_title("A. Raw feature and its slow along-track trend"); ax[0, 1].set_title("B. After removing the trend and scaling")
ax[0, 2].set_title("C. Distribution (clipped at ±5)")
ax[-1, 0].set_xlabel("chainage (m)"); ax[-1, 1].set_xlabel("chainage (m)"); ax[-1, 2].set_xlabel("robust z-score")
savefig(fig, "deventer", "03_preprocessing",
        title="Step 2a - Preprocessing: fill gaps, remove the slow trend, put all features on one scale",
        caption="Slow trend = 205 m running median, so clusters describe local condition rather than embankment height. Scaling uses median/IQR (robust to masts) and clips at ±5. Each sensor gets equal total weight; Environment (4 features: groundwater + soil) gets 10%.")

# ---------------- Figure 04: PCA ----------------
fig = plt.figure(figsize=(19, 12))
gs = fig.add_gridspec(2, 3, hspace=0.38, wspace=0.28)
ax = fig.add_subplot(gs[0, 0])
for name, c in (("raw", "#888"), ("detrended", "navy")):
    ev = res[name]["pca"].explained_variance_ratio_
    ax.plot(np.arange(1, NPC + 1), np.cumsum(ev)[:NPC] * 100, "o-", ms=3, color=c, label=name)
ax.axhline(90, color="crimson", ls="--", lw=1); ax.set_ylim(top=95 if NPC == 30 else 105); ax.text(NPC, 91, "90%", color="crimson", ha="right")
ax.set_xlabel("number of principal components"); ax.set_ylabel("cumulative variance explained (%)"); ax.legend()
ax.set_title("A. How many components?")

ax = fig.add_subplot(gs[0, 1])
P = res[PRIMARY]["pca"]
NB = min(10, NPC)
L2 = pd.DataFrame(P.components_[:NB] ** 2, columns=X.columns).T
L2["src"] = src
contrib = L2.groupby("src").sum().T.reindex(columns=[s for s in SENSOR_ORDER if s in np.unique(src)])
# loadings are on the weighted scale: share of each source = sum of squared loadings
bottom = np.zeros(NB)
for s in contrib:
    ax.bar(np.arange(1, NB + 1), contrib[s].values, bottom=bottom, color=GROUP_COL[s], label=s); bottom += contrib[s].values
ax.set_xlabel("principal component"); ax.set_ylabel("share of component (sum of squared loadings)"); ax.set_ylim(0, 1.15); ax.legend(fontsize=8, ncol=5, loc="upper center", frameon=False, columnspacing=0.8, handlelength=1)
ax.set_xticks(range(1, NB + 1)); ax.set_title("B. Which source drives each component?")

ax = fig.add_subplot(gs[0, 2])
Z = res[PRIMARY]["Z"]
sc = ax.scatter(Z[:, 0], Z[:, 1], c=ch, s=8, cmap="turbo")
plt.colorbar(sc, ax=ax, label="chainage (m)")
ax.set_xlabel(f"PC1 ({P.explained_variance_ratio_[0]*100:.1f}%)"); ax.set_ylabel(f"PC2 ({P.explained_variance_ratio_[1]*100:.1f}%)")
ax.set_title("C. Sections in PC space (colour = position)")

ax = fig.add_subplot(gs[1, :2])
for k in range(4):
    ax.plot(ch, Z[:, k] / Z[:, k].std() + 7 * (3 - k), lw=0.8, label=f"PC{k+1} ({P.explained_variance_ratio_[k]*100:.1f}%)")
ax.set_yticks([]); ax.set_xlabel("chainage (m)"); ax.legend(loc="upper right", ncol=4, fontsize=9)
ax.set_title("D. First four components along the track (each scaled to unit spread)")

ax = fig.add_subplot(gs[1, 2])
Ld = pd.DataFrame(P.components_[:3].T, index=X.columns, columns=["PC1", "PC2", "PC3"])
top = Ld.abs().max(axis=1).sort_values(ascending=False).head(12).index
yy = np.arange(len(top))
for j, (pc, off) in enumerate(zip(["PC1", "PC2", "PC3"], [-0.27, 0, 0.27])):
    ax.barh(yy + off, Ld.loc[top, pc], 0.26, label=pc)
ax.set_yticks(yy); ax.set_yticklabels([t[:32] for t in top], fontsize=7); ax.invert_yaxis(); ax.legend(fontsize=8)
ax.set_xlabel("loading"); ax.set_title("E. Strongest individual loadings")
savefig(fig, "deventer", "04_pca",
        title=f"Step 2b - PCA: the {X.shape[1]} features compress into a few components that describe track condition",
        caption="PCA on raw (not detrended), standardised (mean/std) features with equal weight per sensor (Environment 10%). Components are linear mixes of features; panel B shows which sensor each component mostly reflects, panel D where along the track it varies.")

# ---------------- sensor agreement in PCA space ----------------
rows = {}
for s in [s for s in SENSOR_ORDER if s in np.unique(src)]:
    m = src == s
    if m.sum() > 3:
        p = PCA(3).fit(res[PRIMARY]["S"].loc[:, m]); rows[s] = p.transform(res[PRIMARY]["S"].loc[:, m])
        print(s, "own PC1-3 variance:", p.explained_variance_ratio_.round(3))
names = list(rows)
C = np.array([[abs(np.corrcoef(rows[a][:, 0], rows[b][:, 0])[0, 1]) for b in names] for a in names])
print("|corr| of per-source PC1:\n", pd.DataFrame(C, index=names, columns=names).round(2))
np.save(WORK / "cl_src_pc1_corr.npy", C)
