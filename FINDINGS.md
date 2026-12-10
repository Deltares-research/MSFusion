# Deventer multi-scale fusion – first-pass findings

Scripts (run in order): `s1_build_dataset.py` → `s2_signatures.py` → `s3_insar_model.py` → `s4_transfer.py`.
Intermediate tables in `work/`, figures in `outputs/` (11–16). All results use spatial block CV (500 m blocks) where models are involved.

## 1. Data QA / build
- 1,314 sections; profiles = 60 bins x 0.25 m (-7.5..7.5 m) per source; features rebuilt as z relative to section centre (removes datum offset: MLS − AHN ≈ 43.3 m, sd 0.25).
- AHN6 − AHN4 median dz ≈ 0 (sd 0.11 m); step of ≈ −0.1 m at chainage ≈ 4850–4950 and a spike near 390 m (works/structure, not subsidence).
- Gaps: GLG at chainage 1047–1122; MLS at both ends (11 sections); AHN4/MLS colour empty. InSAR consensus target available for 1,311 sections (period 1 vs 2 correlation 0.59).
- Decorrelation lengths: roughness 65–115 m, GLG ≈ 500 m, InSAR ≈ 25 m → 500 m CV blocks.

## 2. Option C – signatures and anomalies
- Profile structure (rails, ballast shoulders, ditches) is clearly resolved in all three sensors; MLS also reaches the slope/embankment edge.
- Unsupervised clustering mostly splits "smooth vs noisy" sections (k=2 by silhouette, 0.39–0.45); weakly related to InSAR (Kruskal p ≈ 0.002–0.009, but median |vel| 0.32 vs 0.27 mm/yr) and GLG.
- Anomaly scores (isolation forest + Mahalanobis + autoencoder + robust-z) agree across sensors (Spearman 0.56–0.68); 19 sections flagged top-5 % by all three (e.g. chainage ≈ 362–407, 762–772, 1067, 2432–2587).
- Change-points repeat across sensors at ≈ 410, 780, 1030, 2420–2460 m.
- Anomalies do not coincide with the strongest InSAR events (≈ −5 mm/yr near 2150 and 3100 m): rho(anomaly, |InSAR|) ≈ 0.04–0.13.

## 3. Option A – predicting InSAR velocity
- Signed velocity: no out-of-block skill for any feature group or model (rho −0.1…0.13, null 0.01 ± 0.02); period-swap rho ≈ −0.02…−0.07 although the two periods themselves correlate 0.50 (the ceiling).
- Only weak signal for |velocity| / instability magnitude: rho 0.23, AUC 0.64 for the lowest 15 %.
- Interpretation: with ~4 InSAR points per section, per-track LOS differences, and no vertical decomposition, the target is noisy; geometric features at 5 m scale do not explain it. Needs better target (ascending/descending decomposition, coherence weighting, longer windows) before drawing conclusions.

## 4. Option E / F – sensor transfer and feature translation to MLS
- Bin-level translation AHN4+AHN6 → MLS (HGB): Spearman 0.31–0.61 vs 0.03–0.42 for raw AHN feature (identity); planarity 0.61, linearity 0.56, roughness 0.52. Errors grow at |cross-track| > 5 m and at high MLS density.
- Section-level translation improves mean Spearman 0.48 → 0.52 (local, detrended 0.32 → 0.35); gains concentrated in planarity/linearity and outer-profile features; height-shape features are already well aligned.
- Signature transfer: MLS-trained signature/anomaly model applied to raw AHN: anomaly rho 0.55, top-10 % precision 0.41–0.43; using translated features: rho 0.63, precision 0.59. Cluster labels transfer moderately (ARI 0.2–0.3, agreement ≈ 0.72–0.78).
- Not done: density-matched degradation of MLS at point level (per-point feature files are not in the delivery directory).

## 5. Context validation
- 19 BRO objects (2 CPT, 13 BHR-GT, 1 BHR-G; correction: at chainage 0–2,360 m, not 5,800–6,600 m — chainage runs from the NE end). No GeoLab tests within 2 km. Mean anomaly near objects 0.55 vs 0.49 elsewhere – not meaningful; no independent labels exist.

## 5b. Helicopter point clouds (added)
- **Data**: 12 georizon ZIPs (19.7 GB, ~8.8 GB unique) in `new_pointclouds\` on P. Heli_FP LAZ, epochs 2020-05, 2020-09, 2024-03, 2024-07, 2026-03 (2020-09 and 2024-07 cover only ~40 sections). Classification unusable; RD/NAP.
- **Sampling**: same scheme as gpkg (5 m sections, 0.25 m bins over ±7.5 m, PCA features r=0.5/1.0 m) via `sample_heli.py`, 0.12 m voxelised. Validated vs AHN4: median dz −1…+3 cm, ρ 0.99.
- **Offset correction** (`heli_offset.py`): smooth 205 m crest offset removed (2024 flight had 5–10 cm offset). Afterwards crest change ≈ 0 ± 1 cm. Removes real settlement at >200 m scale: local-change detector only.
- **Vegetation mask** (`s6_mask.py`): bin kept if p90−p10(z) < 0.15 m, roughness < 0.04, planarity > 0.45, n ≥ 5 in both epochs; |dz| > 30 cm dropped. Outer-zone p90|dz| median 35.7 → 3.0 cm. Catenary/masts inflate z_std in ~120 sections/epoch (use the range statistic; AHN/MLS features not yet checked for this).
- **Results**: InSAR is not predictable (signed ρ ≈ 0 with or without heli features) and uncorrelated with measured heli dz (signed ρ ≤ 0.1; masked: crest 2020–26 −0.01, mid +0.08, outer +0.07). |InSAR vel| vs crest |dz| p90 ρ = 0.29 (mid 0.27, outer 0.05); HGB block-CV |vel|: base 0.17, +masked change 0.31, masked only 0.28 – modest, possibly shared location/works effects. Heli epoch anomalies correlate 0.69–0.80. AHN→heli2026 translation works for texture features (planarity ρ 0.34→0.82, roughness 0.77→0.84). Masked change from static features: weak (outer 0.28, others ≈ 0 or chainage-driven).
- **Candidate local changes (unverified)**: chainage ~1080–1100, ~1500, ~2500, ~3100, ~3800, and 4850–5000 m (likely build/removal).
- **New gpkg**: `Deventer_ET_fusion_heli.gpkg` (original untouched), 1314 × 518 columns incl. heli features and 27 `heli_dzm_*` masked change columns.

## 5c. Epoch change + environment vs InSAR displacement (window-matched)
- Scripts `chg_build.py` → `chg_tests.py` → `chg_figs.py`; figures in `clustering_figures\insar_change\` (20–23), tables `work\chg_*.csv`.
- Only the heli 2020-05 → 2024-03 window lies inside the InSAR record (3.6–3.8 yr); 2024-26 is not covered (record ends Dec 2024), 2020-26 and AHN4→AHN6 are compared against the full-record trend/rate only. Heli masked changes are stored in cm.
- Signal sizes are similar: heli change sd ≈ 6 mm per 25 m bin (noise ≈ 1 cm), InSAR cumulative sd ≈ 3.7 mm.
- Result: of 10 change–InSAR pairs (25 m bins, shift-null) only heli 2020-24 mid (ρ 0.21) beats the null, and 2024-26 mid is significant with the opposite sign; slopes ≈ 0, PS-level ρ ≈ 0. HGB block-CV skill is ≤ 0 for change, change+env and for env (null 95% ≈ −0.007). No evidence that change + GLG/soil explain InSAR.
- Only 8 bins have both |heli| > 1 cm and |InSAR| > 5 mm (7 agree in sign): candidates around chainage 1110–1140, 2160, 2440, 2860, 3090 and 5690 m; too few to test.

## 6. Caveats / next steps
- Biggest open issue is the target: improve InSAR (asc/desc decomposition, point-level model with `insar_points`, time-series features: seasonality/acceleration).
- Evaluate anomalies against known assets (bridges, switches, crossings) if a track asset layer can be obtained.
- Add point-level density-matching if the enriched point-cloud files become available.
- Then reporting: workflow document and signature catalogue (SITO outputs 1–4).
