"""CPT interpretation (Robertson 1990 soil behaviour type index Ic) and panels for figure 16."""
import numpy as np, pandas as pd, pyogrio
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch
from pathlib import Path
import matplotlib.pyplot as plt
import csv, glob

HERE = Path(__file__).resolve().parents[2]
GPKG = {"deventer": r"P:\11212716-011-et-ms-fusion\1.Deventer_railway_data\Deventer_ET_fusion.gpkg",
        "dronten": r"P:\11212716-011-et-ms-fusion\2.Dronten_railway_data\Dronten_ET_fusion.gpkg"}
DMAX, DZ = 15.0, 0.1
CLASSES = [("sand (Ic<2.05)", "#ffd23f"), ("silty sand (2.05-2.6)", "#e8a33d"), ("silt / silty clay (2.6-2.95)", "#9bd18b"),
           ("clay (2.95-3.6)", "#2e8b57"), ("peat / organic (>3.6)", "#6b3e26")]
BOUNDS = [0, 2.05, 2.6, 2.95, 3.6, 10]
CMAP = ListedColormap([c for _, c in CLASSES]); NORM = BoundaryNorm(BOUNDS, len(CLASSES))
LEGEND = [Patch(color=c, label=n) for n, c in CLASSES]


def ic_profile(d):
    """Ic on a regular DZ depth grid from qc (MPa), friction ratio (%). Water table assumed 1 m, unit weight 18 kN/m3."""
    z = d.depth.values; qc = d.coneresistance.values * 1000.0; fr = d.frictionratio.values
    sv = 18.0 * z; svp = np.maximum(sv - 9.81 * np.maximum(z - 1.0, 0), 5.0)
    qt = np.maximum((qc - sv) / svp, 1.0)
    frc = np.clip(fr, 0.1, 10.0)
    ic = np.sqrt((3.47 - np.log10(qt)) ** 2 + (np.log10(frc) + 1.22) ** 2)
    ic[~np.isfinite(qc) | ~np.isfinite(fr)] = np.nan
    grid = np.arange(0, DMAX, DZ)
    s = pd.Series(ic).groupby(np.floor(z / DZ).astype(int)).median()
    out = np.full(len(grid), np.nan)
    k = s.index.values; k = k[(k >= 0) & (k < len(grid))]
    out[k] = s.loc[k].values
    return grid, pd.Series(out).interpolate(limit=5).values


def load(site):
    h = pd.read_pickle(HERE / "cpt" / f"cpt_header_{site}.pkl"); d = pd.read_pickle(HERE / "cpt" / f"cpt_data_{site}.pkl")
    g = pyogrio.read_dataframe(GPKG[site], columns=["chainage_m"]).sort_values("chainage_m")
    cen = np.array([np.array(geom.coords)[:, :2].mean(0) for geom in g.geometry]); chs = g.chainage_m.values
    rows = []
    for nr, dd in d.groupby("nr"):
        dd = dd.sort_values("depth")
        x, y = dd.x.iloc[0], dd.y.iloc[0]
        dist = np.hypot(cen[:, 0] - x, cen[:, 1] - y); i = dist.argmin()
        if dd.depth.max() < 3 or dd.frictionratio.notna().sum() < 20:
            continue
        grid, ic = ic_profile(dd)
        rows.append(dict(nr=nr, chainage=chs[i], offset=dist[i], ic=ic, depth_max=dd.depth.max()))
    return pd.DataFrame(rows).sort_values("chainage").reset_index(drop=True), np.arange(0, DMAX, DZ)


def name_code(s):
    """Map a BRO soil name to the Ic-class midpoint so the same colours apply."""
    s = str(s).lower()
    if "veen" in s: return 3.8
    if "klei" in s and "kleiig" not in s: return 3.3
    if "silt" in s and "zand" not in s: return 2.8
    if "kleiig" in s or "siltig" in s: return 2.3
    if "zand" in s or "grind" in s or "keitjes" in s or "keien" in s: return 1.8
    return np.nan


def load_bh(site):
    """Boreholes (BHR-GT, BHR-P, BHR-G) as lithology-class profiles on the DZ grid."""
    g = pyogrio.read_dataframe(GPKG[site], columns=["chainage_m"]).sort_values("chainage_m")
    cen = np.array([np.array(geom.coords)[:, :2].mean(0) for geom in g.geometry]); chs = g.chainage_m.values
    grid = np.arange(0, DMAX, DZ); rows = []
    for t, col in [("BHR-GT", "geotechnicalSoilName"), ("BHR-P", "standardSoilName"), ("BHR-G", "soilNameNEN5104")]:
        f = HERE / "cpt" / f"{t}_data_{site}.pkl"
        if not f.exists():
            continue
        d = pd.read_pickle(f)
        if not len(d):
            continue
        for nr, dd in d.groupby("nr"):
            prof = np.full(len(grid), np.nan)
            for _, r in dd.iterrows():
                prof[(grid >= r.top) & (grid < r.bottom)] = name_code(r[col])
            if np.isfinite(prof).sum() * DZ < 1.0:
                continue
            dist = np.hypot(cen[:, 0] - dd.x.iloc[0], cen[:, 1] - dd.y.iloc[0]); i = dist.argmin()
            rows.append(dict(nr=nr, type=t, chainage=chs[i], ic=prof, x=dd.x.iloc[0], y=dd.y.iloc[0]))
    have = [(r["x"], r["y"]) for r in rows]
    for f in glob.glob(str(HERE / "dino" / "**" / "DINO_GeologischBooronderzoekBoormonsterprofiel" / "*.csv"), recursive=True):
        rr = list(csv.reader(open(f, encoding="latin1")))
        x, y = float(rr[2][1]), float(rr[2][2])
        dist = np.hypot(cen[:, 0] - x, cen[:, 1] - y); i = dist.argmin()
        if dist[i] > 300 or any(np.hypot(x - a, y - b) < 5 for a, b in have):
            continue
        jj = [k for k, r in enumerate(rr) if r and r[0].startswith("LITHOLOGIE LAGEN")]
        if not jj:
            continue
        j = jj[0] + 2
        prof = np.full(len(grid), np.nan)
        for r in rr[j:]:
            if len(r) < 8 or not r[0].replace(".", "").isdigit():
                break
            main, tag = r[3].lower(), (r[7] + " " + r[9]).lower()
            c = 3.8 if main == "veen" else 3.3 if main == "klei" else 2.8 if main == "leem" else (2.3 if "klei" in tag or "silt" in tag else 1.8) if main in ("zand", "grind") else np.nan
            prof[(grid >= float(r[0])) & (grid < float(r[1]))] = c
        if np.isfinite(prof).sum() * DZ < 1.0:
            continue
        rows.append(dict(nr=Path(f).stem, type="DINO", chainage=chs[i], ic=prof, x=x, y=y)); have.append((x, y))
    return pd.DataFrame(rows).sort_values("chainage").reset_index(drop=True)


def load_ves(site, maxdist=1000):
    """DINO vertical electrical soundings: apparent resistivity vs depth proxy (L/2 / 3)."""
    g = pyogrio.read_dataframe(GPKG[site], columns=["chainage_m"]).sort_values("chainage_m")
    cen = np.array([np.array(geom.coords)[:, :2].mean(0) for geom in g.geometry]); chs = g.chainage_m.values
    out = []
    for f in glob.glob(str(HERE / "dino" / "DINO_GeoElectrischOnderzoek" / "*.csv")):
        rr = list(csv.reader(open(f, encoding="latin1")))
        x, y = float(rr[2][1]), float(rr[2][2])
        dist = np.hypot(cen[:, 0] - x, cen[:, 1] - y); i = dist.argmin()
        if dist[i] > maxdist:
            continue
        j = [k for k, r in enumerate(rr) if r and r[0] == "L/2"][0] + 1
        L, R = [], []
        for r in rr[j:]:
            try:
                L.append(float(r[0])); R.append(float(r[4]))
            except (ValueError, IndexError):
                continue
        if len(L) >= 4:
            out.append(dict(nr=Path(f).stem, chainage=chs[i], dist=dist[i], depth=np.array(L) / 3.0, rho=np.array(R)))
    return out


def soft_thickness(ic, top=10.0):
    n = int(top / DZ)
    return np.nansum(ic[:n] >= 2.95) * DZ, np.isfinite(ic[:n]).sum() * DZ


def draw(ax_d, ax_e, C, xmax, width=15, color="#2e8b57", marker="o", label=None, legend=True):
    for _, r in C.iterrows():
        ax_d.imshow(r.ic[:, None], aspect="auto", extent=[r.chainage - width / 2, r.chainage + width / 2, DMAX, 0], cmap=CMAP, norm=NORM,
                    interpolation="nearest")
    ax_d.plot(C.chainage, np.full(len(C), -0.35), marker=marker, ls="", color=color, ms=5, clip_on=False, label=label)
    ax_d.set_xlim(0, xmax); ax_d.set_ylim(DMAX, 0); ax_d.grid(False)
    ax_d.set_ylabel("depth below ground (m)")
    th = np.array([soft_thickness(ic)[0] for ic in C.ic])
    ax_e.vlines(C.chainage, 0, th, color=color, lw=3)
    ax_e.plot(C.chainage, th, marker, color=color, ms=6, label=label)
    ax_e.set_ylim(0, 10); ax_e.set_ylabel("clay + peat in\ntop 10 m (m)"); ax_e.set_xlim(0, xmax)
    return th


def combined(site, ax_d, ax_e, xmax, ch, lab, med):
    """CPTs (Ic) and boreholes (descriptions) in one depth panel plus one thickness panel; prints stats per cluster."""
    from scipy.stats import spearmanr
    C, _ = load(site); B = load_bh(site)
    th_c = draw(ax_d, ax_e, C, xmax, color="#1f4e79", marker="v", label=f"CPT ({len(C)})")
    th_b = draw(ax_d, ax_e, B, xmax, color="#d95f02", marker="D", label=f"borehole ({len(B)})")
    h = LEGEND + [plt.Line2D([], [], marker="v", ls="", color="#1f4e79", label=f"CPT ({len(C)})"), plt.Line2D([], [], marker="D", ls="", color="#d95f02", label=f"borehole ({len(B)})")]
    ax_d.legend(handles=h, ncol=1, loc="center right", frameon=True, framealpha=0.95, fontsize=9, title="soil type / marker")
    ax_e.legend(loc="upper right", fontsize=9)
    A = pd.concat([C.assign(src="CPT", th=th_c), B.assign(src="BH", th=th_b)], ignore_index=True)
    A["lab"] = lab[np.abs(ch[:, None] - A.chainage.values[None]).argmin(0)]
    ok = np.isfinite(med)
    A["insar"] = np.interp(A.chainage, ch[ok], med[ok])
    print("soft thickness by cluster (CPT+BH)\n", A.groupby("lab").th.agg(["count", "median", "mean"]).round(2).to_string())
    print("Spearman soft vs InSAR:", spearmanr(A.th, A.insar))
    return A

