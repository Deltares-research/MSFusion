"""Compare section InSAR velocity medians between the 4 tracks within the same period (Deventer, Dronten)."""
import itertools, re
from pathlib import Path
import numpy as np, pandas as pd, pyogrio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.common import cpt_interp as ci

OUT = Path(__file__).resolve().parents[2] / "outputs"
for site in ["deventer", "dronten"]:
    g = pyogrio.read_dataframe(ci.GPKG[site], read_geometry=False).sort_values("chainage_m").reset_index(drop=True)
    cols = {}
    for c in g.columns:
        m = re.match(r"insar_(.+)_VV_(\d{4}_\d{4})_velocity_median$", c)
        if m:
            cols[(m.group(1), m.group(2))] = c
    for period in ["2019_2023", "2020_2024"]:
        tr = [t for (t, p) in cols if p == period]
        pairs = list(itertools.combinations(tr, 2))
        n = len(tr)
        fig = plt.figure(figsize=(5 * max(len(pairs), 1), 11))
        gs = fig.add_gridspec(2, max(len(pairs), 1), height_ratios=[1, 1.1])
        ax = fig.add_subplot(gs[0, :])
        for t in tr:
            v = g[cols[(t, period)]]
            ax.plot(g.chainage_m, v, ".", ms=2, label=f"{t} (n={v.notna().sum()})")
        ax.set_xlabel("Chainage (m)"); ax.set_ylabel("Velocity median (mm/yr, LOS)")
        ax.set_title(f"{site} {period}: section velocity per track"); ax.legend(markerscale=5)
        for i, (a, b) in enumerate(pairs):
            x, y = g[cols[(a, period)]], g[cols[(b, period)]]
            ok = x.notna() & y.notna()
            s = fig.add_subplot(gs[1, i])
            if ok.sum() > 2:
                s.scatter(x[ok], y[ok], s=6, alpha=0.5)
                lim = [min(x[ok].min(), y[ok].min()), max(x[ok].max(), y[ok].max())]
                s.plot(lim, lim, "k--", lw=1)
                r = np.corrcoef(x[ok], y[ok])[0, 1]
                s.set_title(f"{a[:8]} vs {b[:8]}\nn={ok.sum()} r={r:.2f} MAD={np.abs(x[ok] - y[ok]).mean():.2f}", fontsize=9)
                print(site, period, a, b, "n", ok.sum(), "r", round(r, 3), "mean diff", round((x[ok] - y[ok]).mean(), 2),
                      "MAD", round(np.abs(x[ok] - y[ok]).mean(), 2), flush=True)
            else:
                s.set_title(f"{a[:8]} vs {b[:8]}: n={ok.sum()} (no overlap)", fontsize=9)
            s.set_xlabel(a); s.set_ylabel(b)
        fig.tight_layout()
        fig.savefig(OUT / f"insar_track_compare_{site}_{period}.png", dpi=110)
        plt.close(fig)
