"""Dronten figure 11: all satellite points (PS) per cluster, boxplots (see cl_psbox.py)."""
import numpy as np, pandas as pd
from src.common.cl_common import *
from src.clustering.cl_psbox import ps_by_cluster

cl = pd.read_csv(WORK / "clusters_dronten.csv").sort_values("chainage_m").reset_index(drop=True)
ch = cl.chainage_m.values
lab = np.where(cl.outlier_both, 0, cl.cluster).astype(int)
K = lab.max()
COL = {**{i + 1: plt.cm.tab10(i) for i in range(K)}, 0: "#222222"}
groups = list(range(1, K + 1)) + [0]
tick = [f"C{g}" for g in range(1, K + 1)] + ["Outlier"]
P = pd.read_parquet(r"P:\11212716-011-et-ms-fusion\2.Dronten_railway_data\ps_model\points_features.parquet",
                    columns=["chainage_m", "within_15m", "mean_velocity", "period"])
P = P[P.within_15m.astype(bool)]
obs, n95 = ps_by_cluster("dronten", ch, lab, P.chainage_m.values, P.mean_velocity.values, P.period.values, "line-of-sight velocity (mm/yr)",
                         "Dronten: InSAR velocity of all satellite points per section type",
                         "Line-of-sight velocity (negative = moving away from the satellite), all 4 tracks pooled.", COL, tick, groups)
print(f"eta2 {obs:.3f} null95 {n95:.3f}")
