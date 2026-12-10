"""Figure 12 (validation): GLG, soil and AHN/heli change per cluster vs a circular-shift null."""
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import kruskal
from src.common.cl_common import *

style()
cl = pd.read_csv(WORK / "clusters_deventer.csv")
S = pd.read_csv(WORK / "sections_features.csv")
H = pd.read_csv(WORK / "heli_dz_sections.csv")
lab = np.where(cl.outlier_both, 0, cl.cluster).astype(int)
K = lab.max()
_, COL = cluster_palette(K)
groups, tick = list(range(1, K + 1)) + [0], [f"C{g}" for g in range(1, K + 1)] + ["Out"]
NG = len(groups)
V = {
    "GLG left (m, groundwater level indicator)": S.env_glg_left.values,
    "Soil 5 m: class 3 (0/1)": (S.env_soil_5m_dominant == S.env_soil_5m_dominant.max()).astype(float).values,
    "AHN4 to AHN6 change, track core (m)": S.ahn_dz_core.values,
    "Heli 2020-2024 height change (m)": H["2024-03-2020-05"].values,
    "Heli 2024-2026 height change (m)": H["2026-03-2024-03"].values,
    "Heli 2020-2026 height change (m)": H["2026-03-2020-05"].values,
}
print(S.env_soil_5m_dominant.value_counts().to_dict())
rng = np.random.default_rng(0)
shifts = rng.integers(50, len(lab) - 50, 300)


def eta2(v, l):
    ok = np.isfinite(v); v, l = v[ok], l[ok]
    return sum((l == g).sum() * (v[l == g].mean() - v.mean()) ** 2 for g in np.unique(l)) / ((v - v.mean()) ** 2).sum()


rows = []
fig, axs = plt.subplots(2, 3, figsize=(19, 10))
for a, (name, v) in zip(axs.ravel(), V.items()):
    ok = np.isfinite(v)
    data = [v[ok & (lab == g)] for g in groups]
    obs = eta2(v, lab); null = np.array([eta2(v, np.roll(lab, s)) for s in shifts])
    p = kruskal(*[d for d in data if len(d) > 2]).pvalue
    rows.append(dict(variable=name, eta2=obs, null95=np.percentile(null, 95), above_null=obs > np.percentile(null, 95), kruskal_p=p))
    if "Soil" in name:
        a.bar(range(NG), [d.mean() * 100 for d in data], color=[COL[g] for g in groups], alpha=0.7)
        a.set_ylabel("sections on class 3 (%)")
    else:
        vp = a.violinplot(data, positions=range(NG), showextrema=False, widths=0.9)
        for b, g in zip(vp["bodies"], groups):
            b.set_facecolor(COL[g]); b.set_alpha(0.35)
        a.boxplot(data, positions=range(NG), widths=0.22, showfliers=False, patch_artist=True,
                  boxprops=dict(facecolor="white"), medianprops=dict(color="k", lw=2))
        lo, hi = np.nanpercentile(v, [1, 99]); a.set_ylim(lo - 0.1 * (hi - lo), hi + 0.1 * (hi - lo))
        if "change" in name: a.axhline(0, color="grey", lw=0.8, ls="--")
    a.set_xticks(range(NG)); a.set_xticklabels(tick)
    a.set_title(f"{name}\neta$^2$={obs:.2f} (95% null {np.percentile(null, 95):.2f})", fontsize=11)
R = pd.DataFrame(rows); print(R.round(4).to_string(index=False))
R.to_csv(WORK / "cl_validation_env_deventer.csv", index=False)
fig.tight_layout(rect=(0, 0.07, 1, 0.94))
savefig(fig, "deventer", "12_validation_env_change", "Groundwater separates the section types; height change differs only through a few outlier sections",
        "Per cluster: violin = distribution, box = quartiles. eta$^2$ = share of variance explained by cluster, compared with the 95th percentile of a circular-shift null. "
        "Caution: GLG and soil were weak inputs to the clustering (10% weight), so their difference is partly built in; the height-change variables were not inputs (only their edge p90 summaries were). Heli eta$^2$ above the null is driven by the few outlier sections (huge spread); the typical clusters C1-C4 overlap.")
