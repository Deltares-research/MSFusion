"""Subsurface-grounded anomaly detection for a 'new time step' (the change columns), tested against InSAR.
Normal = what the earlier state (AHN4 features) + subsurface + environment predict for the change.
A: out-of-fold residual of that model (spatial block CV).  B: distance to the cluster of sections with similar subsurface/env/earlier state.
InSAR is never an input; it is only the test.  Usage: python anom_detect.py [deventer|dronten ...]   (env WIN = smoothing window in sections)"""
import os, sys, warnings
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, mannwhitneyu, rankdata
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from xgboost import XGBRegressor
from src.common.reg_cv import load, smooth, folds, HERE
from src.common.cl_common import sensor_of

warnings.filterwarnings("ignore")
W = int(os.environ.get("WIN", 21))
FLAG_Q = 0.90        # flag the top 10 % of sections
NSHIFT = 500
OUT = HERE / "clustering_figures" / "anomaly"
OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(0)


def robust_sd(x):
    return 1.4826 * np.nanmedian(np.abs(x - np.nanmedian(x))) or np.nanstd(x) or 1.0


def oof_resid(ch, T, X, w):
    """out-of-fold residual of every column of T predicted from X"""
    R = np.full(T.shape, np.nan)
    Z = (X - X.mean(0)) / np.where(X.std(0) == 0, 1, X.std(0))
    for tr, te in folds(ch, w):
        for j in range(T.shape[1]):
            m = XGBRegressor(n_estimators=150, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.5,
                             min_child_weight=10, n_jobs=-1, random_state=0).fit(Z[tr], T[tr, j])
            R[te, j] = T[te, j] - m.predict(Z[te])
    return R


def score_from_z(Zr):
    return np.sqrt(np.nanmean(Zr ** 2, axis=1))


def cluster_z(T, Xc, k=6):
    pc = PCA(n_components=min(10, Xc.shape[1]), random_state=0).fit_transform((Xc - Xc.mean(0)) / np.where(Xc.std(0) == 0, 1, Xc.std(0)))
    lab = KMeans(k, n_init=10, random_state=0).fit_predict(pc)
    Zc = np.zeros_like(T)
    for g in range(k):
        m = lab == g
        for j in range(T.shape[1]):
            med = np.median(T[m, j]); sd = max(robust_sd(T[m, j]) if m.sum() > 20 else 0, 0.2 * robust_sd(T[:, j]))
            Zc[m, j] = (T[m, j] - med) / sd
    return Zc, lab


def insar_anomaly(y, w=5, bg=81):
    s = pd.Series(y)
    ya = s.rolling(w, center=True, min_periods=1).mean() - s.rolling(bg, center=True, min_periods=20).median()
    return ya.values


def shift_null(stat, score, mask, n=NSHIFT):
    out = []
    N = len(score)
    for _ in range(n):
        k = rng.integers(100, N - 100)
        out.append(stat(np.roll(score, k), mask))
    return np.array(out)


def auc(score, mask_lbl):
    sc, lb = score[mask_lbl[0]], mask_lbl[1][mask_lbl[0]]
    if lb.sum() < 5 or (~lb).sum() < 5:
        return np.nan
    r = rankdata(sc)
    return (r[lb].sum() - lb.sum() * (lb.sum() + 1) / 2) / (lb.sum() * (~lb).sum())


def run(site):
    ch, y, D, sets, static = load(site)
    n = len(ch)
    chg = sets["change (noise-aware)"]
    chg = [c for c in chg if D[c].round(6).value_counts(normalize=True, dropna=True).iloc[0] < 0.9]   # drop saturated/constant change columns
    print("change columns used:", chg)
    env_sub = [c for c in D.columns if c.startswith(("env_", "sub_"))]
    early = [c for c in D.columns if sensor_of(c) == "AHN4"]
    Tm = smooth(D[chg], W, static).values
    X_with = smooth(D[early + env_sub], W, static).values
    X_wo = smooth(D[early], W, static).values
    R_with, R_wo = oof_resid(ch, Tm, X_with, W), oof_resid(ch, Tm, X_wo, W)
    sd_w = np.array([robust_sd(R_with[:, j]) for j in range(Tm.shape[1])])
    sd_o = np.array([robust_sd(R_wo[:, j]) for j in range(Tm.shape[1])])
    sA = score_from_z(R_with / sd_w)         # anomaly given subsurface
    sN = score_from_z(R_wo / sd_o)           # anomaly without subsurface
    Zc, lab = cluster_z(Tm, D[early + env_sub].fillna(D[early + env_sub].median()).values)
    sB = score_from_z(Zc)
    r2gain = 1 - np.nanmean(R_with ** 2, 0) / np.nanmean(R_wo ** 2, 0)

    ya = insar_anomaly(y)
    have = ~np.isnan(ya)
    sd_ya = robust_sd(ya[have])
    lbl = np.abs(ya) > 2 * sd_ya
    absya = np.abs(ya)
    ok = have & ~np.isnan(sA)
    flags = {k: v > np.nanquantile(v, FLAG_Q) for k, v in (("A: residual (with subsurface)", sA), ("A0: residual (no subsurface)", sN),
                                                         ("B: cluster distance", sB))}
    flags["explained by subsurface (A0 flag, not A)"] = flags["A0: residual (no subsurface)"] & ~flags["A: residual (with subsurface)"]
    soft = D["sub_soft_frac_0_2m"].fillna(D["sub_soft_frac_0_2m"].median()).values if "sub_soft_frac_0_2m" in D else None
    glg = D["env_glg_left"].fillna(D["env_glg_left"].median()).values
    cond = {"soft soil 0-2 m (top quartile)": soft >= max(np.quantile(soft, .75), 0.3) if soft is not None else None,
            "GLG extreme (top/bottom 10 %)": (glg >= np.quantile(glg, .9)) | (glg <= np.quantile(glg, .1))}

    rows = []
    scores = {"A: residual (with subsurface)": sA, "A0: residual (no subsurface)": sN, "B: cluster distance": sB}
    for name, s in scores.items():
        stat_auc = lambda sc, m: auc(sc, (m & ~np.isnan(sc), lbl))
        stat_rho = lambda sc, m: spearmanr(sc[m & ~np.isnan(sc)], absya[m & ~np.isnan(sc)])[0]
        a, rho = stat_auc(s, ok), stat_rho(s, ok)
        na, nr = shift_null(stat_auc, s, ok), shift_null(stat_rho, s, ok)
        f = flags[name]
        p_mw = mannwhitneyu(absya[ok & f], absya[ok & ~f]).pvalue if (ok & f).sum() > 5 else np.nan
        rows.append(dict(site=site, detector=name, auc=a, auc_null_mean=na.mean(), auc_null_p95=np.quantile(na, .95),
                         auc_p=(np.sum(na >= a) + 1) / (NSHIFT + 1), rho=rho, rho_null_p95=np.quantile(nr, .95),
                         rho_p=(np.sum(nr >= rho) + 1) / (NSHIFT + 1), med_abs_insar_flag=np.nanmedian(absya[ok & f]),
                         med_abs_insar_rest=np.nanmedian(absya[ok & ~f]), mw_p=p_mw))
    T1 = pd.DataFrame(rows)

    g_rows = []
    for fname, f in flags.items():
        for cname, c in cond.items():
            if c is None:
                continue
            obs = (f & c).sum() / max(f.sum(), 1) / max(c.mean(), 1e-9)
            nul = np.array([(np.roll(f, rng.integers(100, n - 100)) & c).sum() / max(f.sum(), 1) / max(c.mean(), 1e-9) for _ in range(NSHIFT)])
            g_rows.append(dict(site=site, flag=fname, condition=cname, enrichment=obs, null_p95=np.quantile(nul, .95),
                               p=(np.sum(nul >= obs) + 1) / (NSHIFT + 1), n_flag=int(f.sum())))
    T2 = pd.DataFrame(g_rows)
    # InSAR by group: grounded (flag A and soft/GLG) vs ungrounded, plus explained-by-subsurface
    grp = {}
    fa = flags["A: residual (with subsurface)"]
    anyc = np.zeros(n, bool)
    for c in cond.values():
        if c is not None:
            anyc |= c
    grp["A flagged, on soft/GLG-extreme ground"] = fa & anyc
    grp["A flagged, on other ground"] = fa & ~anyc
    grp["explained by subsurface"] = flags["explained by subsurface (A0 flag, not A)"]
    grp["not flagged"] = ~(fa | flags["A0: residual (no subsurface)"] | flags["B: cluster distance"])
    T3 = pd.DataFrame([dict(site=site, group=k, n=int((v & ok).sum()), med_abs_insar_anom=np.nanmedian(absya[ok & v]),
                            frac_insar_anomalous=np.mean(lbl[ok & v])) for k, v in grp.items()])

    # planted anomalies: offset of a*sd added to the change columns on 15-section stretches, soft vs stiff ground
    thrA, thrB = np.nanquantile(sA, FLAG_Q), np.nanquantile(sB, FLAG_Q)
    amps = [1, 2, 3, 4]
    pr = []
    sd_col = np.array([robust_sd(Tm[:, j]) for j in range(Tm.shape[1])])
    for a in amps:
        for ground, gm in (("soft", cond["soft soil 0-2 m (top quartile)"]), ("stiff", soft < 0.05)):
            hitA, hitB = [], []
            for _ in range(20):
                starts = rng.choice(np.where(gm)[0], 15)
                inj = np.zeros(n, bool)
                for s0 in starts:
                    inj[s0:s0 + 15] = True
                inj &= gm
                d = np.zeros_like(Tm); d[inj] = a * sd_col * rng.choice([-1, 1], Tm.shape[1])
                zA = score_from_z((R_with + d) / sd_w)
                zc, _ = cluster_z(Tm + d, D[early + env_sub].fillna(D[early + env_sub].median()).values)
                hitA.append(np.nanmean(zA[inj] > thrA)); hitB.append(np.mean(score_from_z(zc)[inj] > thrB))
            pr.append(dict(site=site, amp_sd=a, ground=ground, recall_A=np.mean(hitA), recall_B=np.mean(hitB)))
    T4 = pd.DataFrame(pr)
    for T, nm in ((T1, "insar"), (T2, "ground"), (T3, "groups"), (T4, "planted")):
        T.to_csv(HERE / "work" / f"anom_{nm}_{site}_w{W}.csv", index=False)
    print(f"\n==== {site} (window {W} sections) ====")
    print("R2 gain from subsurface per change column:", np.round(r2gain, 2))
    print(T1.round(3).to_string()); print(T2.round(2).to_string()); print(T3.round(3).to_string()); print(T4.round(2).to_string())
    figs(site, ch, y, ya, sd_ya, scores, flags, cond, lbl, ok, T1, T2, T3, T4, soft)
    return T1


def figs(site, ch, y, ya, sd_ya, scores, flags, cond, lbl, ok, T1, T2, T3, T4, soft):
    S = site.title()
    names = list(scores)
    # 1: anomaly scores along the track vs InSAR
    fig, ax = plt.subplots(len(names) + 2, 1, figsize=(14, 10), sharex=True)
    ax[0].plot(ch, soft, color="#8c564b"); ax[0].set_ylabel("soft soil\nfraction 0-2 m")
    for a, nm in zip(ax[1:-1], names):
        a.plot(ch, scores[nm], color="#1f77b4", lw=.8)
        a.fill_between(ch, 0, scores[nm].max(), where=flags[nm], color="red", alpha=.25, label="flagged (top 10 %)")
        a.set_ylabel(nm.split(":")[0] + "\nanomaly score"); a.set_title(nm, fontsize=9, loc="left")
    ax[-1].plot(ch, ya, color="k", lw=.7)
    ax[-1].fill_between(ch, -ya.max(), ya.max(), where=lbl & ~np.isnan(ya), color="orange", alpha=.3, label="InSAR anomalous (|z|>2)")
    ax[-1].set_ylabel("InSAR velocity minus\nlocal background (mm/yr)"); ax[-1].set_xlabel("chainage (m)")
    ax[0].legend(); ax[1].legend(loc="upper right"); ax[-1].legend(loc="upper right")
    fig.suptitle(f"{S}: where is the new time step anomalous, and does InSAR agree?", fontweight="bold", x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, .96)); fig.savefig(OUT / f"01_scores_vs_insar_{site}.png", dpi=150); plt.close(fig)
    # 2: InSAR test vs null
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    x = np.arange(len(T1))
    ax[0].bar(x, T1.auc, color="#1f77b4"); ax[0].plot(x, T1.auc_null_p95, "r_", ms=40, mew=3, label="95th percentile of shifted null")
    ax[0].axhline(.5, color="k", lw=1); ax[0].set_ylim(.3, .8); ax[0].set_ylabel("AUC: score separates InSAR-anomalous sections")
    ax[1].bar(x, T1.rho, color="#2ca02c"); ax[1].plot(x, T1.rho_null_p95, "r_", ms=40, mew=3)
    ax[1].axhline(0, color="k", lw=1); ax[1].set_ylabel("Spearman: score vs |InSAR anomaly|")
    for a in ax:
        a.set_xticks(x); a.set_xticklabels([d.replace(": ", ":\n") for d in T1.detector], fontsize=9)
    ax[0].legend()
    fig.suptitle(f"{S}: anomaly score against InSAR (bars above the red mark = beyond chance)", fontweight="bold", x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, .94)); fig.savefig(OUT / f"02_insar_test_{site}.png", dpi=150); plt.close(fig)
    # 3: subsurface grounding
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    P = T2.pivot(index="flag", columns="condition", values="enrichment"); Q = T2.pivot(index="flag", columns="condition", values="null_p95")
    P.plot.bar(ax=ax[0], rot=20); ax[0].axhline(1, color="k", lw=1); ax[0].set_ylabel("enrichment (1 = as expected by chance)")
    ax[0].set_title("Are flagged sections on soft / extreme-GLG ground?", fontsize=10)
    T3.set_index("group")[["frac_insar_anomalous"]].plot.barh(ax=ax[1], legend=False, color="#d62728")
    ax[1].axvline(lbl[ok].mean(), color="k", ls="--", label="all sections"); ax[1].legend()
    ax[1].set_xlabel("fraction of sections that are InSAR-anomalous"); ax[1].set_title("InSAR confirmation by group", fontsize=10)
    fig.suptitle(f"{S}: are the anomalies grounded in the subsurface?", fontweight="bold", x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, .94)); fig.savefig(OUT / f"03_subsurface_grounding_{site}.png", dpi=150); plt.close(fig)
    # 4: planted power
    fig, ax = plt.subplots(figsize=(8, 5))
    for gnd, ls in (("soft", "-"), ("stiff", "--")):
        t = T4[T4.ground == gnd]
        ax.plot(t.amp_sd, t.recall_A, "o" + ls, color="#1f77b4", label=f"A residual, {gnd} ground")
        ax.plot(t.amp_sd, t.recall_B, "s" + ls, color="#ff7f0e", label=f"B cluster, {gnd} ground")
    ax.axhline(.1, color="k", lw=1, label="chance (10 % flag rate)"); ax.set_xlabel("planted change anomaly (x robust sd of the change)")
    ax.set_ylabel("fraction of planted sections detected"); ax.legend(fontsize=8); ax.grid(alpha=.3)
    ax.set_title(f"{S}: how large must an anomaly be to be seen?", fontweight="bold", loc="left")
    fig.tight_layout(); fig.savefig(OUT / f"04_planted_power_{site}.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    for s in (sys.argv[1:] or ["deventer", "dronten"]):
        run(s)
