"""Figure 11: all satellite points (PS) per cluster, boxplots (see cl_psbox.py). Replaces the section-median violins of cl_step5b.py."""
import numpy as np, pandas as pd
from src.common.cl_common import *
from src.clustering.cl_psbox import ps_by_cluster

cl = pd.read_csv(WORK / "clusters_deventer.csv")
ch = cl.chainage_m.values
lab = np.where(cl.outlier_both, 0, cl.cluster).astype(int)
K = lab.max()
_, COL = cluster_palette(K)
groups = list(range(1, K + 1)) + [0]
tick = [f"C{g}" for g in range(1, K + 1)] + ["Outlier"]
P = pd.read_parquet(r"P:\11212716-011-et-ms-fusion\1.Deventer_railway_data\ps_model\points_clean.parquet", columns=["chainage", "absdist", "trend_raw", "period"])
P = P[P.absdist <= 15]
obs, n95 = ps_by_cluster("deventer", ch, lab, P.chainage.values, P.trend_raw.values, P.period.values, "vertical-equivalent trend (mm/yr)",
                         "InSAR trend of all satellite points per section type: the boxes overlap almost completely",
                         "Vertical-equivalent trend over each record, all 4 tracks and both periods pooled.", COL, tick, groups)
print(f"eta2 {obs:.3f} null95 {n95:.3f}")
