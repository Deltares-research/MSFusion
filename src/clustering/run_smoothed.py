"""Run the clustering chain with the moving-average smoothing switched on (outputs to *_smoothed folders)."""
import os, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
env = dict(os.environ, SMOOTH_W="21")
steps = sys.argv[1:] or ["cl_step2", "cl_step3", "cl_step4", "cl_step5", "cl_step11", "cl_step6", "cl_step2b_simple",
                         "cl_insar_overlay", "cl_dronten", "cl_compare", "cl_features_view", "cl_cov_vs_corr"]
for s in steps:
    r = subprocess.run([sys.executable, "-W", "ignore", "-m", f"src.clustering.{s}"], env=env, capture_output=True, text=True, cwd=ROOT)
    print("==", s, "exit", r.returncode)
    print("\n".join((r.stdout + r.stderr).strip().splitlines()[-6:]))
    if r.returncode:
        break
