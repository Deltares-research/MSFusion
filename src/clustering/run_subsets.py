"""Re-run the PCA + clustering chain (figs 03-12) on subsets of the input sources, always with the environment features (ENV).

Usage: python -m src.clustering.run_subsets [--smooth] [subset names...]
Each subset gets its own copy of work/ (work_sub/<tag>) and figures (clustering_figures_subsets/<tag>/deventer).
Afterwards run summarize_subsets.py for the cross-subset comparison.
"""
import os, shutil, subprocess, sys
from pathlib import Path
import pandas as pd
import numpy as np

HERE = Path(__file__).resolve().parents[2]
SUBSETS = {
    "ALL_reference": ["AHN4", "AHN6", "MLS", "Heli", "Environment"],
    "AHN4+ENV": ["AHN4", "Environment"],
    "AHN6+ENV": ["AHN6", "Environment"],
    "MLS+ENV": ["MLS", "Environment"],
    "Heli+ENV": ["Heli", "Environment"],
    "AHN4+AHN6+ENV": ["AHN4", "AHN6", "Environment"],
    "ENV_only": ["Environment"],
    "SUB+ENV": ["Environment", "Subsurface"],
    "ALL+SUB": ["AHN4", "AHN6", "MLS", "Heli", "Environment", "Subsurface"],   # full set plus CPT/borehole features (25% weight)
    "CHANGE+ENV": ["Environment", "CHANGE"],   # only epoch differences (AHN6-AHN4, heli date differences) plus environment
    "CHANGE_only": ["CHANGE"],
    "NOISE+ENV": ["Environment", "CHANGE", "NOISE"],   # change above the noise floor only (soft threshold), plus environment
    "NOISE_only": ["CHANGE", "NOISE"],
    "NOISE+SUB+ENV": ["Environment", "CHANGE", "NOISE", "Subsurface"],   # noise-aware change + environment + CPT/borehole features
}
NOISE_FLOOR = {"ahn6_chg_": 0.05, "heli_dzm_": 0.02}   # metres: AHN epoch differences ~5 cm, heli ~2 cm
AHN_CHG = ["d_ahn6_ahn4_zrel_core", "d_ahn6_ahn4_zrel_mid", "d_ahn6_ahn4_zrel_outer", "d_ahn6_ahn4_zrel_asym"]
STEPS = ["cl_step2", "cl_step3", "cl_step4", "cl_step5", "cl_step11", "cl_step6"]


def main():
    args = sys.argv[1:]
    smooth = "--smooth" in args
    names = [a for a in args if not a.startswith("--")] or list(SUBSETS)
    base = HERE / ("work_smoothed" if smooth else "work")
    sys.path.insert(0, str(HERE))
    from src.common.cl_common import sensor_of
    for tag in names:
        sens = SUBSETS[tag]
        dest = HERE / ("work_sub_smoothed" if smooth else "work_sub") / tag
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(base, dest)
        F = pd.read_csv(base / "cl_features_deventer.csv")
        keep = ["section_id", "chainage_m"] + [c for c in F.columns if sensor_of(c) in sens]
        F = F[keep]
        if "CHANGE" in sens:
            # signed height differences only (no roughness / texture); AHN change is renamed so it falls in the AHN6 group
            X = pd.read_csv(base.parent / "work" / "sections_features.csv").set_index("section_id")
            chg = X.loc[F.section_id, AHN_CHG].reset_index(drop=True)
            chg = chg.rename(columns={c: "ahn6_chg_" + c[len("d_ahn6_ahn4_"):] for c in AHN_CHG})
            Fb = pd.read_csv(base / "cl_features_deventer.csv")
            hel = Fb[[c for c in Fb.columns if c.startswith("heli_dzm_") and not c.endswith("p90abs")]]
            envc = [c for c in Fb.columns if sensor_of(c) == "Environment"] if "Environment" in sens else []
            F = pd.concat([Fb[["section_id", "chainage_m"] + envc], chg, hel], axis=1)
            if "NOISE" in sens:
                for c in F.columns:
                    for p, fl in NOISE_FLOOR.items():
                        if c.startswith(p):
                            v = F[c].fillna(0.0)
                            print(f"   {c}: {(v.abs() > fl).mean() * 100:.0f}% of sections above {fl} m")
                            F[c] = np.sign(v) * np.clip(v.abs() - fl, 0, 0.5)   # below the floor = no detectable change; jumps capped at 0.5 m
            keep = list(F.columns)
        if "Subsurface" in sens:
            from src.clustering.sub_features import sub_features
            F = pd.concat([F, sub_features("deventer", F.chainage_m.values)], axis=1)
            keep = list(F.columns)
        F[keep].to_csv(dest / "cl_features_deventer.csv", index=False)
        print(f"#### {tag}: {len(keep) - 2} features from {sens}", flush=True)
        env = dict(os.environ, RUN_TAG=tag)
        env.pop("SMOOTH_W", None)
        if smooth:
            env["SMOOTH_W"] = "21"
        for s in STEPS:
            r = subprocess.run([sys.executable, "-W", "ignore", "-m", f"src.clustering.{s}"], env=env, capture_output=True, text=True, cwd=HERE)
            (dest / f"log_{s}.txt").write_text(r.stdout + r.stderr, encoding="utf-8")
            print("  ==", s, "exit", r.returncode, flush=True)
            if r.returncode:
                print("\n".join((r.stdout + r.stderr).strip().splitlines()[-8:]))
                break


if __name__ == "__main__":
    main()
