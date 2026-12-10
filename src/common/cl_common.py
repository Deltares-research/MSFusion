"""Shared helpers for the section clustering workflow: figure style, feature table construction and cleaning."""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parents[2]
import os
SMOOTH_W = int(os.environ.get("SMOOTH_W", 0))   # >0: moving-average window (sections) applied to sensor features before standardising
WORK = HERE / ("work_smoothed" if SMOOTH_W else "work")   # work_smoothed is a copy of work/, so inputs resolve there too
FIGROOT = HERE / ("clustering_figures_smoothed" if SMOOTH_W else "clustering_figures")
RUN_TAG = os.environ.get("RUN_TAG", "")   # feature-subset run (see run_subsets.py): own copy of work/ and own figure folder
if RUN_TAG:
    WORK = HERE / ("work_sub_smoothed" if SMOOTH_W else "work_sub") / RUN_TAG
    FIGROOT = HERE / ("clustering_figures_subsets_smoothed" if SMOOTH_W else "clustering_figures_subsets") / RUN_TAG


def cluster_palette(K):
    """Names and colours per cluster label (0 = outlier). The Deventer k=4 names are fixed; other k get plain numbered tab10 colours."""
    if K == 4:
        names = {1: "Standard at-grade\ntrack", 2: "Raised track,\ndeep groundwater", 3: "Slope structures /\nvegetation",
                 4: "High embankment\ncrest", 0: "line-like\nstructures"}
        col = {1: "#1f77b4", 2: "#ff7f0e", 3: "#2ca02c", 4: "#d62728", 0: "#222222"}
    else:
        names = {g: "" for g in range(0, K + 1)}
        col = {**{g: plt.cm.tab10(g - 1) for g in range(1, K + 1)}, 0: "#222222"}
    return names, col


def smooth_features(Xi):
    """Centred moving mean along chainage for sensor columns; environment columns (groundwater, soil) are left unchanged."""
    if not SMOOTH_W:
        return Xi
    sens = [c for c in Xi.columns if not c.startswith(("env_", "sub_"))]
    out = Xi.copy()
    out[sens] = Xi[sens].rolling(SMOOTH_W, center=True, min_periods=max(2, SMOOTH_W // 3)).mean()
    return out
GPKG = r"P:\11212716-011-et-ms-fusion\1.Deventer_railway_data\Deventer_ET_fusion.gpkg"

GROUP_COL = {"AHN4": "#1f77b4", "AHN6": "#2ca02c", "MLS": "#ff7f0e", "Heli": "#9467bd", "Environment": "#8c564b", "Subsurface": "#e377c2"}
SENSOR_ORDER = ["AHN4", "AHN6", "MLS", "Heli", "Environment", "Subsurface"]


def style():
    plt.rcParams.update({"font.size": 12, "axes.titlesize": 14, "axes.titleweight": "bold", "axes.labelsize": 12,
                         "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 100, "savefig.dpi": 200,
                         "axes.grid": True, "grid.alpha": 0.25, "legend.frameon": False})


def savefig(fig, site, name, title=None, caption=None):
    d = FIGROOT / site
    d.mkdir(parents=True, exist_ok=True)
    if title:
        if RUN_TAG:   # takeaway wording was written for the full-feature run; the tag shows which feature set this is
            title = f"[{RUN_TAG}] " + title
        fig.suptitle(title, fontsize=17, fontweight="bold", x=0.01, ha="left", y=0.995)
    if caption:
        fig.text(0.01, 0.005, caption, fontsize=10.5, color="#444", ha="left", va="bottom", wrap=True)
    fig.savefig(d / f"{name}.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", d / f"{name}.png")


def sensor_of(col):
    for p, s in (("ahn4_", "AHN4"), ("ahn5_", "AHN5"), ("ahn6_", "AHN6"), ("mls_", "MLS"), ("heli", "Heli"), ("dzm_", "Heli"),
                 ("env_", "Environment"), ("sub_", "Subsurface")):
        if col.startswith(p):
            return s
    return None


def load_deventer_raw():
    """All candidate (non-InSAR) section columns for Deventer, with a sensor label per column."""
    X = pd.read_csv(WORK / "sections_features.csv")
    HF = pd.read_csv(WORK / "heli_features.csv")
    HM = pd.read_csv(WORK / "heli_changes_masked.csv")
    for d in (HF, HM):
        assert (d.section_id.values == X.section_id.values).all()
    heli = pd.concat([HF.drop(columns=["section_id", "chainage_m"]), HM.drop(columns=["section_id", "chainage_m"])], axis=1)
    heli = heli.rename(columns={c: ("heli_" + c if c.startswith("dzm_") else c) for c in heli.columns})
    raw = pd.concat([X.drop(columns=["section_id", "chainage_m"]), heli], axis=1)
    raw = raw[[c for c in raw.columns if sensor_of(c) is not None]]
    return X[["section_id", "chainage_m"]], raw


def clean_features(raw, max_nan=0.2, corr_thr=0.95):
    """Stepwise cleaning; returns the clean table and a log of the number of columns after each step."""
    log = [("start", raw.shape[1])]
    df = raw.copy()
    # soil codes are categorical (kept as dominant-class one-hot is overkill here: keep numeric heterogeneity only)
    drop = [c for c in df if c.endswith(("_n_points", "_n_valid"))]
    df = df.drop(columns=drop); log.append(("counts / n_valid", df.shape[1]))
    drop = [c for c in df if "soil_" in c and any(k in c for k in ("_left", "_center", "_right", "_dominant"))]
    df = df.drop(columns=drop); log.append(("categorical soil codes (flags added later)", df.shape[1]))
    # absolute heights carry embankment elevation / sensor datum, not condition
    drop = [c for c in df if c.endswith(("_z_median", "_z_p10", "_z_p90")) and "zrel" not in c]
    df = df.drop(columns=drop)
    log.append(("absolute heights", df.shape[1]))
    # std columns are inflated by masts / catenary / vegetation (the p90-p10 span is even more affected)
    drop = [c for c in df if c.endswith("_std") or c.endswith("_z_std") or "_std_" in c]
    df = df.drop(columns=drop); log.append(("mast-sensitive std columns", df.shape[1]))
    drop = [c for c in df if c.endswith("_frac")]
    df = df.drop(columns=drop); log.append(("masked-change coverage fractions", df.shape[1]))
    nanfrac = df.isna().mean()
    df = df.loc[:, nanfrac <= max_nan]; log.append((f">{int(max_nan*100)}% NaN", df.shape[1]))
    df = df.loc[:, df.nunique() > 5]; log.append(("near-constant", df.shape[1]))
    # greedy duplicate removal inside each sensor group
    keep = []
    for s in SENSOR_ORDER + ["AHN5"]:
        cols = [c for c in df if sensor_of(c) == s]
        if not cols:
            continue
        cm = df[cols].rank().corr().abs()
        sel = []
        for c in cols:
            if all(cm.loc[c, k] < corr_thr for k in sel):
                sel.append(c)
        keep += sel
    df = df[keep]
    # dominant soil class (only classes 2 and 3 occur) as 0/1 flags, kept regardless of the filters above
    for d in ("5m", "12m"):
        col = f"env_soil_{d}_dominant"
        if col in raw:
            df[f"env_soil_{d}_is_class3"] = (raw[col] == 3).astype(float).where(raw[col].notna())
    log.append((f"duplicates (|rho|>{corr_thr}) + soil flags", df.shape[1]))
    return df, log
