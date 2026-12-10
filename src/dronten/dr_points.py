"""Dronten step 2: point-level displacement model (clean EGMS d(t) -> trend/accel/annual; distance-aware section links; block CV)."""
import json
from pathlib import Path
import numpy as np, pandas as pd, geopandas as gpd
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parents[2]
P = Path(r"P:\11212716-011-et-ms-fusion\2.Dronten_railway_data")
OUT = P / "ps_model"; OUT.mkdir(exist_ok=True)
K, SIGMA, COH_MIN, BLOCK_M = 6, 6.0, 0.6, 300
TARGETS = ["trend", "accel", "ann_cos", "ann_sin"]

# ---------------- sections geometry ----------------
g = gpd.read_file(P / "Dronten_ET_fusion.gpkg").sort_values("chainage_m").reset_index(drop=True)
S = pd.read_csv(P / "Dronten_ET_sections.csv").sort_values("chainage_m").reset_index(drop=True)
assert (g.section_id.values == S.section_id.values).all()
c0 = np.array([l.coords[0] for l in g.geometry]); c1 = np.array([l.coords[-1] for l in g.geometry])
mid = (c0 + c1) / 2
cr = (c1 - c0) / np.linalg.norm(c1 - c0, axis=1, keepdims=True)   # cross-section direction
tang = np.c_[cr[:, 1], -cr[:, 0]]
tang = np.where((np.gradient(mid, axis=0) * tang).sum(1, keepdims=True) < 0, -tang, tang)
norm = np.c_[-tang[:, 1], tang[:, 0]]
stree = cKDTree(mid)

# ---------------- points + links ----------------
Q = pd.read_csv(P / "Dronten_ET_insar_points.csv.gz")
dcols = [c for c in Q.columns if c.isdigit()]
Q["track"] = Q.track_identifier; Q["period"] = Q.observation_period.str.replace("-", "_")
Q["dataset"] = Q.track + "_" + Q.period
Q = Q[Q.within_30m.astype(bool)].reset_index(drop=True)
Pxy = Q[["x_rd_m", "y_rd_m"]].values
cand = stree.query(Pxy, k=14)[1]
rel = Pxy[:, None, :] - mid[cand]
a = (rel * tang[cand]).sum(-1); c = (rel * norm[cand]).sum(-1)
fp = np.hypot(np.maximum(np.abs(a) - 2.5, 0), np.maximum(np.abs(c) - 7.5, 0))
o = np.argsort(fp, axis=1)[:, :K]; r = np.arange(len(Q))[:, None]
sec, dfoot, dcent, along = cand[r, o], fp[r, o], np.hypot(a, c)[r, o], a[r, o]
Q["absdist"] = Q.distance_to_centreline_m.abs(); Q["cross"] = Q.cross_track_m; Q["chainage"] = Q.chainage_m
print("links: median d_foot0 %.2f m, p90 %.2f m" % (np.median(dfoot[:, 0]), np.percentile(dfoot[:, 0], 90)))


# ---------------- clean target per dataset ----------------
def design(t):
    tc = t - t.mean()
    return np.c_[np.ones_like(tc), tc, 0.5 * tc ** 2, np.cos(2 * np.pi * t), np.sin(2 * np.pi * t)]


rows = []
for ds, idx in Q.groupby("dataset").groups.items():
    idx = np.asarray(idx)
    m = Q.loc[idx]
    ts = m[dcols].values.astype(float)
    ok_d = np.isfinite(ts).sum(0) > 0.9 * len(m)
    dates = pd.to_datetime(np.array(dcols)[ok_d], format="%Y%m%d")
    ts = ts[:, ok_d]
    t = (dates - pd.Timestamp("2000-01-01")).days.values / 365.25
    vert = ts / m.los_up.values[:, None]
    ref = (m.absdist > 15) & (m.temporal_coherence >= 0.7)   # only <=30 m exists: use the outer points as common-mode reference
    cm = np.nanmedian(vert[ref.values], axis=0)
    sel = (m.temporal_coherence >= COH_MIN).values & np.isfinite(vert).all(1)
    dv = vert[sel] - cm
    A = design(t)
    coef, *_ = np.linalg.lstsq(A, dv.T, rcond=None)
    sd = (dv.T - A @ coef).std(0)
    mm = m[sel].copy(); mm["pos"] = idx[sel]
    for j, nm in zip(range(1, 5), TARGETS):
        mm[nm] = coef[j]
    mm["resid_sd"] = sd
    rows.append(mm)
    print(f"{ds}: {sel.sum()} pts, {len(t)} dates, ref pts {int(ref.sum())}, resid sd {np.median(sd):.2f} mm, "
          f"trend median {np.median(coef[1]):.2f} sd {coef[1].std():.2f} mm/yr", flush=True)
D = pd.concat(rows, ignore_index=True)
pos = D.pop("pos").values.astype(int)

# ---------------- features ----------------
base = ["z_std", "roughness_m_r050cm_median", "planarity_r050cm_median", "surface_variation_r050cm_median",
        "verticality_r050cm_median", "roughness_m_r100cm_median", "planarity_r100cm_median", "intensity_median", "z_median",
        "signed_plane_residual_m_r050cm_median", "edge_fraction_r050cm"]
SEC = {}
for s in ("ahn4", "ahn5", "mls"):
    for f in base:
        if f"{s}_{f}" in S:
            SEC[f"{s}_{f}"] = ("mls" if s == "mls" else "ahn", S[f"{s}_{f}"].values)
SEC["ahn_dz_median"] = ("ahn", (S.ahn5_z_median - S.ahn4_z_median).values)
SEC["ahn_dz_p90"] = ("ahn", (S.ahn5_z_p90 - S.ahn4_z_p90).values)
for cname in ("env_glg_center", "env_glg_range", "env_soil_5m_dominant", "env_soil_12m_dominant", "env_soil_5m_heterogeneous"):
    SEC[cname] = ("env", S[cname].values)

sec_, dfoot_, dcent_, along_ = sec[pos], dfoot[pos], dcent[pos], along[pos]
w = np.exp(-(dfoot_ / SIGMA) ** 2); w /= np.maximum(w.sum(1, keepdims=True), 1e-9)
F = {}
F["link_d0"], F["link_dmean"], F["link_dcent0"] = dfoot_[:, 0], dfoot_.mean(1), dcent_[:, 0]
F["link_along0"], F["link_along_absmean"] = along_[:, 0], np.abs(along_).mean(1)
F["w_eff_sections"] = 1 / (w ** 2).sum(1)
for name, (grp, v) in SEC.items():
    vk = v[sec_].astype(float); ok = ~np.isnan(vk); ww = np.where(ok, w, 0)
    F[name + "|nn"] = vk[:, 0]
    F[name + "|kw"] = (np.where(ok, vk, 0) * ww).sum(1) / np.where(ww.sum(1) > 0, ww.sum(1), np.nan)
D = pd.concat([D.reset_index(drop=True), pd.DataFrame(F)], axis=1)
D["abs_cross"] = D.absdist; D["inc"] = D.incidence_angle; D["coh"] = D.temporal_coherence; D["ampdisp"] = D.amplitude_dispersion
G = {"geom": ["chainage", "cross", "abs_cross", "link_d0", "link_dmean", "link_dcent0", "link_along0", "link_along_absmean",
              "w_eff_sections", "inc", "los_up", "los_east", "coh", "ampdisp"]}
for cname in D.columns:
    if "|" in cname:
        G.setdefault(SEC[cname.split("|")[0]][0], []).append(cname)
D.to_parquet(OUT / "points_features.parquet"); json.dump(G, open(OUT / "feature_groups.json", "w"), indent=1)
print("points", D.shape, {k: len(v) for k, v in G.items()})

# ---------------- block CV ----------------
D["block"] = (D.chainage // BLOCK_M).astype(int)
folds = list(GroupKFold(5).split(D, groups=D.block))
Y = D[TARGETS].values; wt = D.coh.values
nn = lambda cols: [c for c in cols if c.endswith("|nn")]
kw = lambda cols: [c for c in cols if c.endswith("|kw")]
geom = G["geom"]
nodist = ("cross", "abs_cross", "link_d0", "link_dmean", "link_dcent0", "link_along0", "link_along_absmean", "w_eff_sections")
allkw = geom + kw(G["ahn"]) + kw(G["mls"]) + kw(G["env"])
sets = {"B0 distance only": ["cross", "abs_cross"], "B1 chainage only": ["chainage"],
        "B2 chainage+distance": ["chainage", "cross", "abs_cross"], "B3 geometry+quality": geom,
        "G+ahn": geom + kw(G["ahn"]), "G+mls": geom + kw(G["mls"]), "G+env": geom + kw(G["env"]),
        "ALL kernel links": allkw, "ALL nearest only": geom + nn(G["ahn"]) + nn(G["mls"]) + nn(G["env"]),
        "ALL kernel, no distance": [c for c in allkw if c not in nodist],
        "ALL kernel, no chainage": [c for c in allkw if c != "chainage"],
        "pointcloud only (no chainage/dist)": [c for c in kw(G["ahn"]) + kw(G["mls"]) if "z_median" not in c]}
sets = {k: [c for c in dict.fromkeys(v) if c in D] for k, v in sets.items()}


def cv_hgb(cols):
    pred = np.zeros_like(Y)
    for tr, te in folds:
        for j in range(4):
            m = HistGradientBoostingRegressor(max_depth=4, learning_rate=0.05, max_iter=200, min_samples_leaf=30,
                                              l2_regularization=1.0, random_state=0)
            m.fit(D.iloc[tr][cols], Y[tr, j], sample_weight=wt[tr]); pred[te, j] = m.predict(D.iloc[te][cols])
    return pred


base_pred = np.zeros_like(Y)
for tr, te in folds:
    for ds in D.dataset.unique():
        a_, b_ = D.dataset.values[tr] == ds, D.dataset.values[te] == ds
        base_pred[te[b_]] = Y[tr][a_].mean(0)


def score(pred, mask=None):
    m = np.ones(len(D), bool) if mask is None else mask
    out = {}
    for j, t in enumerate(TARGETS):
        out[f"skill_{t}"] = 1 - ((Y[m, j] - pred[m, j]) ** 2).sum() / ((Y[m, j] - base_pred[m, j]) ** 2).sum()
        out[f"rho_{t}"] = spearmanr(Y[m, j], pred[m, j])[0]
    out["skill_mean"] = np.mean([out[f"skill_{t}"] for t in TARGETS])
    return out


res, preds = [], {}
for name, cols in sets.items():
    p = cv_hgb(cols); preds[name] = p
    r_ = score(p); r_.update(features=name, n_features=len(cols)); res.append(r_)
    print(f"HGB {name:36s} n={len(cols):3d} skill_mean={r_['skill_mean']:+.3f} " +
          " ".join(f"{t}:{r_['skill_'+t]:+.3f}(rho {r_['rho_'+t]:+.2f})" for t in TARGETS), flush=True)
R = pd.DataFrame(res); R.to_csv(HERE / "work" / "dronten_model_results.csv", index=False)

bins = pd.cut(D.absdist, [0, 2, 5, 7.5, 15, 30]); rows = []
for name in ("B1 chainage only", "B3 geometry+quality", "ALL kernel links", "ALL kernel, no chainage"):
    for b in bins.cat.categories:
        s_ = score(preds[name], (bins == b).values)
        rows.append(dict(config=name, bin=str(b), n=int((bins == b).sum()), skill_mean=s_["skill_mean"], skill_trend=s_["skill_trend"]))
RB = pd.DataFrame(rows); RB.to_csv(HERE / "work" / "dronten_model_by_distance.csv", index=False)
print(RB.round(3).to_string())

# ---------------- figures ----------------
fig, ax = plt.subplots(1, 2, figsize=(20, 7), gridspec_kw={"width_ratios": [1.3, 1]})
M = R.set_index("features")[[f"skill_{t}" for t in TARGETS]]; M.columns = TARGETS
im = ax[0].imshow(M.values, cmap="RdBu_r", vmin=-0.5, vmax=0.5, aspect="auto")
ax[0].set_xticks(range(4)); ax[0].set_xticklabels(TARGETS); ax[0].set_yticks(range(len(M))); ax[0].set_yticklabels(M.index, fontsize=8)
for i in range(M.shape[0]):
    for j in range(4):
        ax[0].text(j, i, f"{M.values[i, j]:+.2f}", ha="center", va="center", fontsize=7)
ax[0].set_title("Dronten: block-CV skill vs per-dataset training-mean baseline"); plt.colorbar(im, ax=ax[0], shrink=0.6)
for name, gg in RB.groupby("config"):
    ax[1].plot(range(len(gg)), gg.skill_mean, "o-", label=name)
ax[1].set_xticks(range(5)); ax[1].set_xticklabels(RB.bin.unique()); ax[1].axhline(0, color="k", lw=0.5)
ax[1].set_xlabel("distance to track (m)"); ax[1].set_ylabel("mean skill"); ax[1].legend(fontsize=7); ax[1].set_title("Skill by distance")
plt.tight_layout(); plt.savefig(HERE / "outputs" / "44_dronten_ps_skill.png", dpi=100); plt.close()

best = R.sort_values("skill_mean").iloc[-1].features
fig, ax = plt.subplots(2, 4, figsize=(20, 9))
for j, t in enumerate(TARGETS):
    for i, name in enumerate(("B1 chainage only", best)):
        a_ = ax[i, j]; a_.scatter(Y[:, j], preds[name][:, j], s=3, alpha=0.3)
        lim = np.percentile(Y[:, j], [1, 99]); a_.plot(lim, lim, "k--", lw=0.8); a_.set_xlim(lim); a_.set_ylim(lim)
        a_.set_title(f"{t} | {name}\nrho={spearmanr(Y[:, j], preds[name][:, j])[0]:.2f}", fontsize=8)
        a_.set_xlabel("observed"); a_.set_ylabel("predicted (held-out blocks)")
plt.tight_layout(); plt.savefig(HERE / "outputs" / "45_dronten_ps_pred_vs_obs.png", dpi=100); plt.close()

D["ann_amp"] = np.hypot(D.ann_cos, D.ann_sin)
fig, ax = plt.subplots(1, 2, figsize=(18, 5.5))
for nm, a_ in zip(("trend", "ann_amp"), ax):
    for tg, gg in D.groupby("dataset"):
        a_.scatter(gg.chainage, gg[nm], s=3, alpha=0.4, label=tg)
    a_.set_xlabel("chainage (m)"); a_.set_ylabel(nm)
ax[0].legend(fontsize=6, markerscale=3)
plt.tight_layout(); plt.savefig(HERE / "outputs" / "46_dronten_ps_trend_chainage.png", dpi=100); plt.close()
