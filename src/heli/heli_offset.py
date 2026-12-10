import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = r"P:\11212716-011-et-ms-fusion\1.Deventer_railway_data"
S = D + r"\new_pointclouds\sampled\\"
O = r"D:\et-ms-fusion\outputs\\"
W = r"D:\et-ms-fusion\work\\"
E = {"2020-05": "HELI20200507_v12", "2024-03": "HELI20240321_v12", "2026-03": "HELI20260328_v12"}
ids = [f"DEV_{i:05d}" for i in range(1, 1315)]
CREST = list(range(22, 38))  # |cross| < 2 m
WIN = 41  # sections = 205 m

p = pd.read_csv(D + r"\Deventer_ET_profiles.csv.gz", usecols=["source", "section_id", "cross_bin", "z_median"])
ahn = p[p.source == "AHN4"].pivot_table(index="section_id", columns="cross_bin", values="z_median").reindex(ids)
ch = pd.read_csv(D + r"\Deventer_ET_sections.csv").set_index("section_id").chainage_m.reindex(ids)

prof, off, corr = {}, {}, {}
for k, v in E.items():
    pr = pd.read_csv(S + v + "_profiles.csv.gz")
    z = pr.pivot_table(index="section_id", columns="cross_bin", values="z_median").reindex(ids).reindex(columns=range(60))
    prof[k] = pr
    raw = (z[CREST] - ahn[CREST]).median(axis=1)
    sm = raw.rolling(WIN, center=True, min_periods=10).median()
    off[k] = sm
    corr[k] = z.sub(sm, axis=0)

dz = {}
pairs = [("2024-03", "2020-05"), ("2026-03", "2024-03"), ("2026-03", "2020-05")]
fig, ax = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
for k in E:
    ax[0].plot(ch, off[k] * 100, label=k)
ax[0].set_ylabel("smooth crest offset vs AHN4 (cm)"); ax[0].legend()
secdz = {}
for a, b in pairs:
    m = (corr[a] - corr[b]) * 100
    dz[(a, b)] = m
    secdz[f"{a}-{b}"] = m[CREST].median(axis=1)
    ax[1].plot(ch, secdz[f"{a}-{b}"].rolling(5, center=True, min_periods=1).median(), label=f"{a} - {b}")
ax[1].set_ylim(-10, 10); ax[1].axhline(0, color="k", lw=.5); ax[1].legend()
ax[1].set_ylabel("corrected crest dz (cm)"); ax[1].set_xlabel("chainage (m)")
plt.tight_layout(); plt.savefig(O + "20_heli_offset_corrected.png", dpi=110); plt.close()

fig, ax = plt.subplots(1, 3, figsize=(17, 4.5))
for j, (a, b) in enumerate(pairs):
    m = dz[(a, b)]
    im = ax[j].imshow(m.values.T, aspect="auto", cmap="RdBu", vmin=-6, vmax=6, origin="lower", extent=[0, 1314 * 5, -7.5, 7.5])
    ax[j].set_title(f"corrected dz {a} - {b} (cm)"); ax[j].set_xlabel("chainage (m)"); plt.colorbar(im, ax=ax[j])
plt.tight_layout(); plt.savefig(O + "21_heli_dz_maps_corrected.png", dpi=100); plt.close()

out = pd.DataFrame(secdz); out.insert(0, "chainage_m", ch)
for k in E: out[f"offset_{k}_cm"] = off[k] * 100
out.to_csv(W + "heli_dz_sections.csv")
print(out.describe().round(2).T)
for k in E:
    s = pd.read_csv(S + E[k] + "_sections.csv")
    print(k, "capped r50", s.capped_fraction_r050cm.mean().round(2), "nbr", s.median_neighbors_r050cm.median(), "rough cm", (s.roughness_m_r050cm_median.median() * 100).round(2))
