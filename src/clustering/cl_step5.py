"""Step 5: compare the clusters with InSAR (never used to build them), against a contiguity-preserving null; figure 10."""
import re
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import kruskal
from src.common.cl_common import *

style()
cl = pd.read_csv(WORK / "clusters_deventer.csv")
ins = pd.read_csv(WORK / "insar_cols_deventer.csv")
assert (cl.section_id.values == ins.section_id.values).all()
stems = sorted({re.sub(r"_(n_points|n_velocity_valid|median_distance_m|velocity_\w+)$", "", c) for c in ins.columns if c.startswith("insar_")})


def short(s):
    m = re.match(r"insar_(\d+)_(\d+)_(IW\d)_VV_(\d{4})_(\d{4})", s)
    return f"{m[1]}/{m[2]}\n{m[4][2:]}-{m[5][2:]}"


lab = np.where(cl.outlier_both, 0, cl.cluster).astype(int)   # 0 = outlier
K = lab.max()
groups = [0] + list(range(1, K + 1))
names = ["outlier"] + [f"cluster {c}" for c in range(1, K + 1)]
rng = np.random.default_rng(0)


def eta2(v, l):
    ok = np.isfinite(v)
    v, l = v[ok], l[ok]
    gm = v.mean()
    ssb = sum((l == g).sum() * (v[l == g].mean() - gm) ** 2 for g in np.unique(l))
    return ssb / ((v - gm) ** 2).sum()


def table(suffix, f=np.nanmedian):
    return pd.DataFrame({short(s): [f(ins[f"{s}_{suffix}"].values[lab == g]) if (np.isfinite(ins[f"{s}_{suffix}"].values[lab == g]).any()) else np.nan for g in groups]
                         for s in stems}, index=names)


rows = []
NS = 300
shifts = rng.integers(50, len(lab) - 50, NS)   # circular shift of the label sequence keeps cluster contiguity
for s in stems:
    v = ins[f"{s}_velocity_median"].values
    ok = np.isfinite(v)
    p = kruskal(*[v[ok & (lab == g)] for g in groups if (ok & (lab == g)).sum() > 2]).pvalue
    obs = eta2(v, lab)
    null = np.array([eta2(v, np.roll(lab, sh)) for sh in shifts])
    rows.append(dict(source=short(s).replace("\n", " "), n=ok.sum(), eta2=obs, null_median=np.median(null), null95=np.percentile(null, 95),
                     p_shift=(null >= obs).mean(), kruskal_p=p))
R = pd.DataFrame(rows)
print(R.round(4).to_string(index=False))
print("sources with eta2 above the 95% shift-null:", int((R.eta2 > R.null95).sum()), "of", len(R))

fig, ax = plt.subplots(2, 2, figsize=(18, 11))
for a, suf, title, cmap, fmt, sym in [(ax[0, 0], "velocity_median", "A. Median InSAR velocity per cluster (mm/yr)", "RdBu", ".2f", True),
                                      (ax[1, 0], "velocity_std", "C. Velocity spread inside a section (std, mm/yr)", "viridis", ".2f", False),
                                      (ax[1, 1], "median_distance_m", "D. Distance section -> InSAR points (m)", "magma", ".1f", False)]:
    T = table(suf)
    lim = np.nanmax(np.abs(T.values)) if sym else None
    im = a.imshow(T.values, aspect="auto", cmap=cmap, vmin=-lim if sym else None, vmax=lim)
    a.set_xticks(range(len(T.columns))); a.set_xticklabels(T.columns, fontsize=8); a.set_yticks(range(len(T))); a.set_yticklabels(T.index)
    for i in range(T.shape[0]):
        for j in range(T.shape[1]):
            if np.isfinite(T.values[i, j]):
                a.text(j, i, format(T.values[i, j], fmt), ha="center", va="center", fontsize=8, color="k")
    a.set_title(title); fig.colorbar(im, ax=a, fraction=0.03)
a = ax[0, 1]
x = np.arange(len(R))
a.bar(x, R.null95, color="#cccccc", label="95th percentile of null\n(cluster pattern shifted along the track)")
a.scatter(x, R.eta2, color="crimson", zorder=3, s=60, label="observed")
a.set_xticks(x); a.set_xticklabels([short(s) for s in stems], fontsize=8)
a.set_ylabel("share of InSAR variance explained by cluster (eta squared)"); a.set_title("B. Do clusters explain InSAR velocity more than chance?"); a.legend(fontsize=9)
fig.tight_layout(rect=(0, 0.06, 1, 0.95))
savefig(fig, "deventer", "10_validation_insar", "Clusters vs InSAR: how much of the ground motion do the section types explain?",
        "InSAR was never used for clustering. Panel A-D: cluster medians per InSAR source (track/orbit, period). Panel B: variance of velocity explained by cluster membership vs a null where the same cluster sequence is "
        "circularly shifted along the track (keeps blocks contiguous, so a plain label shuffle would be unfairly easy to beat). Red above grey = real link.")
R.to_csv(WORK / "cl_validation_insar_deventer.csv", index=False)
