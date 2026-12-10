"""Step 4: figures + candidate locations for the change-vs-InSAR test."""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from src.common.cl_common import style, savefig, WORK

style()
W = Path(__file__).resolve().parents[2] / "work"
T = pd.read_csv(W / "chg_points.csv")
R = pd.read_csv(W / "chg_pair_tests.csv")
M = pd.read_csv(W / "chg_model_skill.csv")
BIN = 25.0
nb = int(T.chainage.max() // BIN) + 1
x = (np.arange(nb) + 0.5) * BIN


def series(col, scale=1.0, demean=False, agg="median"):
    D = T[["dataset", "chainage", col]].dropna().copy()
    D["b"] = (D.chainage // BIN).astype(int)
    g = D.groupby(["dataset", "b"])[col].median().unstack("b")
    if demean:
        g = g.sub(g.median(axis=1), axis=0)
    out, sd = np.full(nb, np.nan), np.full(nb, np.nan)
    out[g.columns.values] = g.mean(axis=0, skipna=True).values * scale
    sd[g.columns.values] = g.std(axis=0, skipna=True).values * scale
    return out, sd


# ---------------- 20: what can be tested
fig, ax = plt.subplots(1, 2, figsize=(17, 6.2), gridspec_kw=dict(width_ratios=[1.25, 1]))
a = ax[0]
rec = {"2019_2023": (2019.0, 2023.99), "2020_2024": (2020.0, 2024.98)}
tr = ["015_0310_IW1", "037_0763_IW2", "037_0764_IW2", "088_0309_IW2"]
y = 0
for t in tr:
    for p, (s, e) in rec.items():
        a.barh(y, e - s, left=s, height=0.7, color="#1f77b4" if p == "2019_2023" else "#ff7f0e", alpha=0.85)
        a.text(s + 0.05, y, f"{t} {p}", va="center", fontsize=9.5, color="white", fontweight="bold")
        y += 1
for yr, lab in ((2020.37, "Heli 2020-05"), (2024.2, "Heli 2024-03"), (2026.2, "Heli 2026-03")):
    a.axvline(yr, color="k", ls="--", lw=1.5)
    a.text(yr + 0.03, y + 0.1, lab, rotation=90, va="bottom", fontsize=10.5)
a.axvspan(2020.37, 2024.2, color="#2ca02c", alpha=0.12)
a.text(2022.3, -1.0, "testable: both epochs inside the InSAR record", ha="center", color="#2ca02c", fontweight="bold")
a.axvspan(2024.2, 2026.2, color="#d62728", alpha=0.08)
a.text(2025.2, -1.0, "InSAR ends\n(Dec 2024)", ha="center", color="#d62728", fontweight="bold")
a.set_yticks([]); a.set_xlim(2018.8, 2026.6); a.set_ylim(-1.5, y + 3.5)
a.set_xlabel("year"); a.set_title("A. InSAR record against the point-cloud epochs")
a.grid(axis="y", visible=False)

b = ax[1]
ins, _ = series("cum_w2020_24", demean=True)
hz, _ = series("dz_heli_2020_24_mid", 10)
hc, _ = series("dz_heli_2020_24_crest", 10)
bins = np.linspace(-40, 40, 60)
b.hist(ins[~np.isnan(ins)], bins, color="#1f77b4", alpha=0.7, label=f"InSAR cumulative 2020-24 (sd {np.nanstd(ins):.1f} mm)")
b.hist(hc[~np.isnan(hc)], bins, color="#d62728", alpha=0.6, label=f"Heli change, crest (sd {np.nanstd(hc):.1f} mm)")
b.hist(hz[~np.isnan(hz)], bins, color="#2ca02c", alpha=0.5, label=f"Heli change, mid (sd {np.nanstd(hz):.1f} mm)")
b.set_xlabel("value per 25 m bin (mm)"); b.set_ylabel("number of 25 m bins"); b.legend(fontsize=10.5, loc="upper right")
b.set_title("B. Size of the two signals")
fig.tight_layout(rect=(0, 0.06, 1, 0.93))
savefig(fig, "insar_change", "20_what_can_be_tested",
        title="Only the 2020-2024 window can be compared: heli change and InSAR displacement are both a few mm per 25 m bin",
        caption="InSAR 2024-2026 is not covered (record ends Dec 2024). Each bin = median of the PS points in 25 m of track; InSAR values are relative to the median of their own dataset. Heli change noise is about 1 cm.")

# ---------------- 21: chainage view
cum, cum_sd = series("cum_w2020_24", demean=True)
hm, _ = series("dz_heli_2020_24_mid", 10)
hcr, _ = series("dz_heli_2020_24_crest", 10)
ah, _ = series("dz_ahn4_ahn6", 1000)
glg, _ = series("env_glg")
fig, axs = plt.subplots(4, 1, figsize=(17, 11), sharex=True)
axs[0].plot(x, cum, color="#1f77b4", lw=1.3); axs[0].fill_between(x, cum - cum_sd, cum + cum_sd, color="#1f77b4", alpha=0.2)
axs[0].set_ylabel("InSAR cumulative\n2020-24 (mm)"); axs[0].axhline(0, color="k", lw=0.8)
axs[0].set_title("A. InSAR cumulative vertical displacement 2020-05 to 2024-03 (mean of 8 datasets, band = spread between datasets)")
axs[1].plot(x, hcr, color="#d62728", lw=1.2, label="crest (track)"); axs[1].plot(x, hm, color="#2ca02c", lw=1.2, label="mid (slope)")
axs[1].axhline(0, color="k", lw=0.8); axs[1].set_ylabel("Heli change\n2020-24 (mm)"); axs[1].legend(ncol=2, loc="upper right")
axs[1].set_title("B. Heli height change between the same two epochs (offset-corrected, vegetation-masked)")
axs[2].plot(x, ah, color="#9467bd", lw=1.2); axs[2].axhline(0, color="k", lw=0.8); axs[2].set_ylabel("AHN4 to AHN6\ncore (mm)")
axs[2].set_title("C. AHN4 to AHN6 height change on the track core")
axs[3].plot(x, glg, color="#8c564b", lw=1.5); axs[3].set_ylabel("GLG (m)"); axs[3].set_xlabel("chainage (m)")
axs[3].set_title("D. Environment: groundwater (GLG)")
fig.tight_layout(rect=(0, 0.04, 1, 0.95))
savefig(fig, "insar_change", "21_change_and_insar_along_chainage",
        title="Along the track, InSAR displacement and point-cloud change do not move together",
        caption="Gaps = no heli coverage (before ~600 m) or no valid PS in the bin. The only changes that clearly exceed noise are local (see figure 23).")

# ---------------- 22: tests
fig, ax = plt.subplots(1, 3, figsize=(20, 7), gridspec_kw=dict(width_ratios=[1, 1.15, 1.0]))
a = ax[0]
ok = ~(np.isnan(hm) | np.isnan(cum))
a.scatter(hm[ok], cum[ok], s=22, color="#2ca02c", alpha=0.6)
r = spearmanr(hm[ok], cum[ok])[0]
a.axhline(0, color="k", lw=0.8); a.axvline(0, color="k", lw=0.8)
a.set_xlabel("Heli change 2020-24, mid (mm)"); a.set_ylabel("InSAR cumulative 2020-24 (mm)")
a.set_title(f"A. Best pair: Spearman {r:.2f}\n(cloud-like, almost no slope)")
a = ax[1]
R2 = R.iloc[::-1].reset_index(drop=True)
yy = np.arange(len(R2))
col = ["#d62728" if p < 0.05 else "#7f7f7f" for p in R2.p_shift]
a.barh(yy, R2.rho_bin, color=col, height=0.6)
a.scatter(R2.null95, yy, marker="|", s=250, color="k", zorder=3); a.scatter(-R2.null95, yy, marker="|", s=250, color="k", zorder=3)
a.set_yticks(yy); a.set_yticklabels(R2.pair, fontsize=10.5); a.axvline(0, color="k", lw=0.8)
a.set_xlabel("Spearman rho (25 m bins)"); a.set_title("B. Change vs InSAR, all pairs\n(black ticks = 95% of the shift-null; red = p < 0.05)")
a = ax[2]
Ms = M[M.features.isin(["location (chainage)", "environment", "change", "change + environment"])]
labs = Ms.features.unique()
w = 0.38
for i, (tl, c) in enumerate(zip(Ms.target.unique(), ["#1f77b4", "#ff7f0e"])):
    d = Ms[Ms.target == tl].set_index("features").reindex(labs)
    a.bar(np.arange(len(labs)) + (i - 0.5) * w, d.skill, w, color=c, label=tl)
    a.scatter(np.arange(len(labs)) + (i - 0.5) * w, d.null95, marker="_", s=380, color="k", zorder=3)
a.axhline(0, color="k", lw=0.8); a.set_xticks(np.arange(len(labs))); a.set_xticklabels([l.replace(" + ", "\n+ ").replace(" (", "\n(") for l in labs], fontsize=10)
a.set_ylabel("block-CV skill vs training mean"); a.legend(fontsize=10, loc="lower left")
a.set_title("C. Model skill (HGB, 300 m blocks)\nblack ticks = 95% of shifted-target null")
fig.tight_layout(rect=(0, 0.06, 1, 0.9))
savefig(fig, "insar_change", "22_tests",
        title="Change and environment do not predict the InSAR displacement",
        caption="Rho: 25 m bins pooled over 8 datasets; the null circularly shifts one series along the track (keeps autocorrelation). Models: gradient boosting on PS points, 5-fold chainage-block CV; skill 0 = predicting the training mean.")

# ---------------- 23: candidate locations
big = (np.abs(hcr) > 10) | (np.abs(hm) > 10)
sig = np.abs(cum) > 5
cand = pd.DataFrame({"chainage_m": x, "heli_crest_mm": hcr, "heli_mid_mm": hm, "insar_cum_mm": cum, "ahn_dz_mm": ah, "glg": glg})
cand["heli_big"], cand["insar_big"] = big, sig
cand["agree"] = big & sig & (np.sign(np.where(np.abs(hcr) >= np.abs(hm), hcr, hm)) == np.sign(cum))
cand["conflict"] = big & sig & ~cand.agree
cand.to_csv(W / "chg_candidates.csv", index=False)
fig, ax = plt.subplots(2, 1, figsize=(17, 7.5), sharex=True)
ax[0].plot(x, hcr, color="#d62728", lw=1); ax[0].plot(x, hm, color="#2ca02c", lw=1)
ax[0].fill_between(x, -10, 10, color="k", alpha=0.08); ax[0].set_ylabel("Heli change (mm)")
ax[0].set_title("A. Heli change; grey band = below 1 cm (noise floor)")
ax[1].plot(x, cum, color="#1f77b4", lw=1); ax[1].fill_between(x, -5, 5, color="k", alpha=0.08); ax[1].set_ylabel("InSAR cum (mm)")
ax[1].set_title("B. InSAR; grey band = below 5 mm"); ax[1].set_xlabel("chainage (m)")
for _, rw in cand[cand.agree].iterrows():
    for a in ax: a.axvspan(rw.chainage_m - BIN / 2, rw.chainage_m + BIN / 2, color="#2ca02c", alpha=0.35)
for _, rw in cand[cand.conflict].iterrows():
    for a in ax: a.axvspan(rw.chainage_m - BIN / 2, rw.chainage_m + BIN / 2, color="#ff7f0e", alpha=0.3)
fig.tight_layout(rect=(0, 0.05, 1, 0.94))
savefig(fig, "insar_change", "23_candidate_locations",
        title=f"Where both signals are large: {int(cand.agree.sum())} bins agree (green), {int(cand.conflict.sum())} conflict (orange)",
        caption=f"Bins where heli change > 1 cm AND InSAR |cum| > 5 mm. Only {int((big & sig).sum())} of {int((~np.isnan(hcr) & ~np.isnan(cum)).sum())} bins qualify; agreement is {100 * cand.agree.sum() / max(1, (big & sig).sum()):.0f}% (50% = chance).")
print(cand.agree.sum(), cand.conflict.sum(), (big & sig).sum(), "sd insar/heli", np.nanstd(cum), np.nanstd(hcr), np.nanstd(hm))
print(cand[cand.agree | cand.conflict].round(1).to_string())
