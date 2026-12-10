import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = r"P:\11212716-011-et-ms-fusion\1.Deventer_railway_data"
S = D + r"\new_pointclouds\sampled\\"
O = r"D:\et-ms-fusion\outputs\\"
E = {"2020-05": "HELI20200507", "2024-03": "HELI20240321", "2026-03": "HELI20260328"}
sec = {k: pd.read_csv(S + v + "_sections.csv").set_index("section_id").sort_index() for k, v in E.items()}
prof = {k: pd.read_csv(S + v + "_profiles.csv.gz") for k, v in E.items()}
col = {"2020-05": "tab:blue", "2024-03": "tab:orange", "2026-03": "tab:green"}

fig, ax = plt.subplots(4, 1, figsize=(14, 13), sharex=True)
for k, s in sec.items():
    ax[0].plot(s.chainage_m, s.z_median, color=col[k], label=k, lw=1)
    ax[1].semilogy(s.chainage_m, s.n_points, color=col[k], lw=1)
    ax[2].plot(s.chainage_m, s.roughness_m_r050cm_median * 100, color=col[k], lw=1)
ax[0].set_ylabel("z median (m NAP)"); ax[0].legend(); ax[1].set_ylabel("points / section")
ax[2].set_ylabel("roughness r=0.5 m (cm)")
for a, b in [("2024-03", "2020-05"), ("2026-03", "2024-03"), ("2026-03", "2020-05")]:
    d = (sec[a].z_median - sec[b].z_median).dropna() * 100
    ax[3].plot(sec[a].chainage_m.reindex(d.index), d.rolling(5, center=True, min_periods=1).median(), lw=1, label=f"{a} - {b}")
ax[3].axhline(0, color="k", lw=.5); ax[3].set_ylabel("dz (cm, 5-section median)"); ax[3].set_xlabel("chainage (m)")
ax[3].legend(); ax[3].set_ylim(-10, 10)
plt.tight_layout(); plt.savefig(O + "17_heli_chainage.png", dpi=110); plt.close()

fig, ax = plt.subplots(2, 3, figsize=(16, 8))
def mat(p, c):
    return p.pivot_table(index="section_id", columns="cross_bin", values=c).sort_index()
allsec = [f"DEV_{i:05d}" for i in range(1, 1315)]
for j, (a, b) in enumerate([("2024-03", "2020-05"), ("2026-03", "2024-03"), ("2026-03", "2020-05")]):
    ma, mb = mat(prof[a], "z_median"), mat(prof[b], "z_median")
    m = (ma.reindex(allsec) - mb.reindex(allsec)) * 100
    im = ax[0, j].imshow(m.values.T, aspect="auto", cmap="RdBu", vmin=-10, vmax=10, origin="lower",
                         extent=[0, len(m) * 5, -7.5, 7.5])
    ax[0, j].set_title(f"dz {a} - {b} (cm)"); ax[0, j].set_xlabel("chainage (m)"); ax[0, j].set_ylabel("cross-track (m)")
    plt.colorbar(im, ax=ax[0, j])
for j, k in enumerate(E):
    m = mat(prof[k], "n_points").reindex(allsec)
    im = ax[1, j].imshow(np.log10(m.values.T + 1), aspect="auto", cmap="viridis", origin="lower", extent=[0, len(m) * 5, -7.5, 7.5])
    ax[1, j].set_title(f"log10 points per bin {k}"); ax[1, j].set_xlabel("chainage (m)"); plt.colorbar(im, ax=ax[1, j])
plt.tight_layout(); plt.savefig(O + "18_heli_dz_density_maps.png", dpi=100); plt.close()

# mean cross profile (height relative to section centre) per epoch
fig, ax = plt.subplots(1, 2, figsize=(14, 5))
for k, p in prof.items():
    z = mat(p, "z_median"); zc = z[[29, 30]].mean(1)
    rel = z.sub(zc, axis=0)
    ax[0].plot(-7.5 + .25 * (np.arange(60) + .5), rel.median().values, color=col[k], label=k)
    r = mat(p, "roughness_m_r050cm_median") * 100
    ax[1].plot(-7.5 + .25 * (np.arange(60) + .5), r.median().values, color=col[k], label=k)
ax[0].set_title("median cross-section (height rel. centre, m)"); ax[1].set_title("median roughness r=0.5 m (cm) per bin")
for a in ax: a.set_xlabel("cross-track (m)"); a.legend()
plt.tight_layout(); plt.savefig(O + "19_heli_cross_profile.png", dpi=110); plt.close()

d = pd.DataFrame({f"{a}-{b}": (sec[a].z_median - sec[b].z_median) * 100 for a, b in
                  [("2024-03", "2020-05"), ("2026-03", "2024-03"), ("2026-03", "2020-05")]})
print(d.describe().round(2))
