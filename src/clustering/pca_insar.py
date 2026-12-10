"""PCA per sensor (as in s2) and how the PCs relate to InSAR velocity (each source + consensus)."""
import re
from pathlib import Path
src = (Path(__file__).resolve().parents[2] / "src" / "fusion_baseline" / "s2_signatures.py").read_text()
exec(src.split("# ---- baseline stats")[0])  # X, T, ch, W, OUT, GEOM, SHAPE, sensor_cols, prep, PCA, plt, np, pd

import geopandas as gpd
import seaborn as sns

G = pd.DataFrame(gpd.read_file(r"P:\11212716-011-et-ms-fusion\1.Deventer_railway_data\Deventer_ET_fusion.gpkg")
                 .drop(columns="geometry"))
G = G.set_index("section_id").loc[X.section_id]
tracks = sorted({re.match(r"insar_(\d+_\d+_IW\d_VV)", c).group(1) for c in G if c.startswith("insar_")})
ins = {}
for per in ("2019_2023", "2020_2024"):
    for t in tracks:
        ins[f"{t[:8]}\n{per}"] = G[f"insar_{t}_{per}_velocity_median"].values
ins["consensus\n2019-23"] = T.insar_p1_vel.values
ins["consensus\n2020-24"] = T.insar_p2_vel.values
ins["all-track\nmean"] = T.insar_vel.values
ins = pd.DataFrame(ins)

NPC = 5
SENS = ("ahn4", "ahn6", "mls")
pcs, load, expl = {}, {}, {}
for s in SENS:
    Z, names = prep(sensor_cols(s), local=True)
    p = PCA(n_components=10).fit(Z)
    pcs[s] = pd.DataFrame(p.transform(Z)[:, :NPC], columns=[f"PC{i+1}" for i in range(NPC)])
    load[s] = pd.DataFrame(p.components_[:NPC].T, index=[n.replace(s + "_", "") for n in names],
                           columns=[f"PC{i+1}" for i in range(NPC)])
    expl[s] = p.explained_variance_ratio_

# ---- Fig 30: loadings
fig, axes = plt.subplots(1, 3, figsize=(20, 8))
for a, s in zip(axes, SENS):
    sns.heatmap(load[s], cmap="RdBu_r", center=0, vmin=-0.5, vmax=0.5, ax=a, cbar=a is axes[-1],
                annot=True, fmt=".1f", annot_kws={"size": 6})
    a.set_xticklabels([f"PC{i+1}\n{expl[s][i]:.0%}" for i in range(NPC)], fontsize=8)
    a.tick_params(axis="y", labelsize=7)
    a.set_title(f"{s}: PCA loadings (variance explained below PC name)", fontsize=9)
plt.tight_layout(); plt.savefig(OUT / "30_pca_loadings.png", dpi=100); plt.close()


def rho(x, y):
    m = ~(np.isnan(x) | np.isnan(y))
    if m.sum() < 30:
        return np.nan
    return stats.spearmanr(x[m], y[m])[0]


# circular-shift null: keeps autocorrelation of both series, destroys alignment
rng = np.random.default_rng(0)
shifts = rng.integers(60, len(X) - 60, 300)  # >= 300 m shift

def null_thr(x, y):
    v = [abs(rho(x, np.roll(y, k))) for k in shifts]
    return np.nanpercentile(v, 95)

rows = {}
for s in SENS:
    for mode in ("signed", "abs"):
        R = pd.DataFrame(index=ins.columns, columns=pcs[s].columns, dtype=float)
        S = R.copy()
        for c in ins.columns:
            y = ins[c].values if mode == "signed" else np.abs(ins[c].values)
            for pc in pcs[s].columns:
                x = pcs[s][pc].values
                R.loc[c, pc] = rho(x, y)
        rows[(s, mode)] = R

# significance threshold from a representative pair (null is similar across pairs)
thr = {s: null_thr(pcs[s]["PC1"].values, ins["all-track\nmean"].values) for s in SENS}

fig, axes = plt.subplots(2, 3, figsize=(18, 10), sharey=True)
for j, s in enumerate(SENS):
    for i, mode in enumerate(("signed", "abs")):
        a = axes[i, j]
        R = rows[(s, mode)]
        sns.heatmap(R, cmap="RdBu_r", center=0, vmin=-0.4, vmax=0.4, annot=True, fmt=".2f", annot_kws={"size": 7},
                    ax=a, cbar=False)
        a.set_title(f"{s}: PC vs {'InSAR velocity' if mode == 'signed' else '|InSAR velocity|'}", fontsize=9)
        a.set_xticklabels([f"PC{k+1}\n{expl[s][k]:.0%}" for k in range(NPC)], fontsize=7)
        a.tick_params(axis="y", labelsize=7)
fig.suptitle("Spearman rho between PCA axes and InSAR (per source and consensus); "
             f"|rho| above ~{np.mean(list(thr.values())):.2f} is beyond a circular-shift null (95%)", fontsize=11)
plt.tight_layout(); plt.savefig(OUT / "31_pca_vs_insar_corr.png", dpi=100); plt.close()

# ---- Fig 32: scatter of PCs vs consensus velocity, binned medians
y = ins["all-track\nmean"].values
fig, axes = plt.subplots(3, 4, figsize=(20, 12))
for i, s in enumerate(SENS):
    for j in range(4):
        a = axes[i, j]
        pc = f"PC{j+1}"
        x = pcs[s][pc].values
        m = ~np.isnan(y)
        a.scatter(x[m], y[m], s=5, alpha=0.35, color="grey")
        q = np.quantile(x[m], np.linspace(0, 1, 11))
        idx = np.clip(np.digitize(x[m], q[1:-1]), 0, 9)
        cx = [np.median(x[m][idx == k]) for k in range(10)]
        cy = [np.median(y[m][idx == k]) for k in range(10)]
        a.plot(cx, cy, "o-", color="crimson", label="decile median")
        a.set_ylim(np.nanpercentile(y, 1), np.nanpercentile(y, 99))
        a.set_title(f"{s} {pc}: rho={rho(x, y):+.2f}", fontsize=9)
        a.set_xlabel(pc, fontsize=8)
        if j == 0:
            a.set_ylabel("InSAR velocity, mean of all tracks/periods (mm/yr)", fontsize=7)
axes[0, 0].legend(fontsize=7)
plt.tight_layout(); plt.savefig(OUT / "32_pca_vs_insar_scatter.png", dpi=100); plt.close()

# ---- Fig 33: along chainage, PC1/PC2 and InSAR (smoothed)
fig, axes = plt.subplots(4, 1, figsize=(18, 11), sharex=True)
sm = lambda v: pd.Series(v).rolling(21, center=True, min_periods=5).median()
for a, s in zip(axes[:3], SENS):
    a.plot(ch, sm(pcs[s]["PC1"]), color="navy", label="PC1 (smoothed ~100 m)")
    a.plot(ch, sm(pcs[s]["PC2"]), color="teal", label="PC2")
    a.set_ylabel(s); a.legend(fontsize=7, loc="upper right")
axes[3].plot(ch, y, ".", ms=3, color="grey", label="InSAR section values")
axes[3].plot(ch, sm(y), color="crimson", label="smoothed ~100 m")
axes[3].set_ylabel("InSAR vel (mm/yr)"); axes[3].set_xlabel("chainage (m)"); axes[3].legend(fontsize=7)
plt.tight_layout(); plt.savefig(OUT / "33_pca_chainage_vs_insar.png", dpi=100); plt.close()

# text summary of strongest links
out = []
for (s, mode), R in rows.items():
    st = R.stack()
    k = st.abs().idxmax()
    out.append(f"{s} {mode}: strongest {k[1]} vs {k[0].replace(chr(10), ' ')} rho={st[k]:+.2f}")
print("null 95% |rho|:", {s: round(v, 3) for s, v in thr.items()})
print("\n".join(out))
