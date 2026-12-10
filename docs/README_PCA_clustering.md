# PCA, clustering and InSAR validation: findings (Deventer and Dronten)

**Principle:** InSAR is never a PCA or clustering input. It is only used afterwards to validate the clusters.

## 1. Pipeline

Sections are 5 m long. The scripts are in `src\` (see the root README), run from the repo root `D:\et-ms-fusion`. Figures go to `clustering_figures\<site>\`, tables to `work\`.

| Step | Script | Output (figures) |
|---|---|---|
| Input and cleaning | `cl_step2.py` | 01 input data, 02 feature cleaning, 03 preprocessing, 04 PCA (04b-d: coloured by InSAR) |
| Choose k, cluster | `cl_step3.py` | 05 choosing k, 06 clusters |
| Profiles, track view | `cl_step4.py` | 07 cluster profiles, 08 track view |
| Validation | `cl_step5.py`, `cl_step5b.py`, `cl_step6.py` | 09 contiguity, 10 InSAR validation, 11 InSAR by cluster (boxplot of all PS in each cluster, `cl_step11.py` / `cl_step11_dronten.py`, replaces the old section-median violins of `cl_step5b.py`), 12 environment/change |
| Features | | 13 correlation, 13b covariance, 13c covariance vs correlation PCA, 14 features along chainage |
| Track plots | `cl_insar_global.py` (Deventer), `cl_dronten_insar.py` (Dronten) | 15 and 16: clusters, pooled InSAR and subsurface along the track |
| Feature subsets | `run_subsets.py`, `summarize_subsets.py` | `clustering_figures_subsets\<tag>\`, summary in `...\summary\subset_comparison.png` |

Variants of the main run are in `work_smoothed` / `clustering_figures_smoothed` (smoothed features) and `backup_robust_scaling` (earlier robust scaling).

**Main (unsmoothed) result:**
- **Deventer:** k = 4, with 46 outlier sections.
- **Dronten:** k = 3.
- **Outliers:** sections flagged as outliers in both outlier tests (`outlier_both`).

## 2. Clusters at Deventer (k = 4)

| Cluster | Interpretation | Median pooled vertical trend (mm/yr) |
|---|---|---|
| C1 | Standard at-grade track | -1.20 |
| C2 | Raised track, deep groundwater | -1.27 |
| C3 | Slope structures / vegetation | -1.26 |
| C4 | High embankment crest | -0.87 |
| Outliers | | -1.05 |
| All | | -1.13 |

- The clusters are contiguous along the track (figure 09).
- C4 is the only cluster with a visibly different InSAR level, about 0.3-0.4 mm/yr less subsidence.
- The strongest subsidence is about -5 mm/yr at ~3,100 m. It sits in a C1 section and is not captured by any cluster.

## 3. Clusters at Dronten (k = 3)

| Cluster | Median LOS velocity (mm/yr) |
|---|---|
| C1 | -1.20 |
| C2 | -2.88 |
| C3 | -2.60 |
| Outliers | -1.90 |
| All | -1.70 |

- C2 and C3 sit on the stretch that subsides about 2-3 times faster. The InSAR line steps at the cluster boundaries at ~200 m and ~1,100 m.
- This is the clearer cluster-to-InSAR link of the two sites.
- The Dronten values are line-of-sight velocities (not vertical), so they are not directly comparable with Deventer.

## 4. Do clusters explain InSAR?

η² is the between-cluster share of the variance of section-median InSAR velocity. It is tested against a circular-shift null that keeps the blocks contiguous.

- **Deventer:** η² is 0.01-0.03 for every one of the 8 InSAR sources, always below the null 95th percentile (0.04-0.07). The clusters explain at most 1-3 % of the InSAR variation.
- Cluster differences are visible only for the broad embankment (C4).
- This agrees with the earlier InSAR prediction work (`FINDINGS.md`): signed velocity cannot be predicted from geometry.

## 5. Feature-subset test (Deventer)

The same pipeline was run on subsets of the inputs. All subsets include the environmental (ENV) variables except where noted.

| Subset | k | Outliers | ARI vs full | GLG η² (null 95 %) | InSAR sources above null |
|---|---|---|---|---|---|
| ALL (reference) | 4 | 46 | 1.00 | 0.72 (0.38) | 0/8 |
| AHN4 + ENV | 3 | 55 | 0.18 | 0.12 (0.28) | 0/8 |
| AHN6 + ENV | 5 | 46 | 0.48 | 0.67 (0.41) | 1/8 |
| MLS + ENV | 6 | 66 | 0.34 | 0.39 (0.30) | 2/8 |
| Heli + ENV | 3 | 60 | 0.46 | 0.03 (0.30) | 0/8 |
| AHN4 + AHN6 + ENV | 4 | 39 | 0.79 | 0.72 (0.46) | 0/8 |
| ENV only | 5 | 66 | 0.38 | 0.76 (0.44) | 0/8 |

**Findings:**
- AHN4 + AHN6 + ENV reproduces the full clustering best (ARI 0.79). The two AHN epochs together carry most of the information.
- Single-sensor subsets give different partitions (ARI 0.18-0.48).
- Groundwater (GLG) agreement comes mostly from the ENV inputs: ENV-only gives η² 0.76, and Heli + ENV gives 0.03.
- InSAR is not explained in any subset (0-2 of 8 sources above the null).
- Every subset that contains AHN or Heli has a small cluster at about -0.87 mm/yr, which is probably the high embankment crest. It can be recovered from geometry alone.
- Pooled trend per cluster in each subset (figure 16 per subset):
  - AHN4 + AHN6 + ENV: -1.17, -1.27, -1.47, -0.87
  - AHN6 + ENV: -1.16, -1.29, -1.27, -1.26, -0.87
  - AHN4 + ENV: -1.19, -1.25, -0.88
  - Heli + ENV: -1.22, -1.10, -0.86
  - MLS + ENV: -1.14, -1.21, -1.14, -1.44, -1.33
  - ENV only: -1.08, -1.31, -1.33, -1.33, -1.22
- The smoothed-feature variant of the subset loop (`python -m src.clustering.run_subsets --smooth`) has not been run yet.

## 5b. Subsurface data as a PCA input (CPTs + boreholes)

Until now the CPTs and boreholes were only drawn in figure 16. They are now also an optional PCA group, "Subsurface" (`sub_features.py`, subset tags `ALL+SUB` and `SUB+ENV`; Dronten via `RUN_TAG=ALL+SUB python -m src.clustering.cl_dronten`).

- **Features (4):** share of clay + peat and mean soil code in 0-2 m and in 2-6 m. Only the top 6 m are used because most boreholes are ~2 m deep. Each section takes the nearest sounding within 250 m of chainage (CPT or borehole).
- **Coverage:** at Deventer 92 % of sections have a sounding within 250 m (87 % for 0-2 m, 81 % for 2-6 m). Missing values are filled with the median, so those sections are neutral. This is a coarse approximation, as the "section value" is often a sounding up to 250 m away.
- **Weight:** 25 % of one sensor (Environment is 10 %), since the group is sparse and only 4 features.

| Run | k | Outliers | ARI vs full run | InSAR sources above null |
|---|---|---|---|---|
| Deventer full (reference) | 4 | 46 | 1.00 | 0/8 |
| Deventer full + Subsurface | 4 | 40 | 0.94 | 0/8 |
| Deventer Subsurface + Environment only | 3 | 38 | 0.09 | 0/8 |
| Dronten full + Subsurface | 3 | 28 | 0.995 vs the run without | 5/8 (without: 5/8) |

**Findings:**
- Adding subsurface features **barely changes the clusters** (ARI 0.94 at Deventer, 0.995 at Dronten). The surface and environment data already dominate.
- Clustering on subsurface + environment alone gives a different grouping and still does **not explain InSAR** (η² 0.01, below the null).
- The explanatory power for InSAR is therefore unchanged by including the soundings. Figure 16 is available for these runs in `clustering_figures_subsets\ALL+SUB\` and `...\SUB+ENV\`.
- The main figures and numbers are unchanged. Deventer now counts 145 boreholes (a duplicate-file bug in the DINO loader was fixed).

## 6. Figure 16: clusters, pooled InSAR and subsurface along the track

Panels (the same layout for both sites):
- **A:** cluster and outlier strip.
- **B:** one pooled InSAR line, with the 25-75 % band and the global median.
  - Deventer: 8 sources, ~6,600 PS, vertical-equivalent trend.
  - Dronten: LOS velocity.
- **C1, C2:** every PS at its true along- and across-track position, coloured by velocity.
  - The two panels are the two periods (2019-23 and 2020-24).
- **D:** soil type from CPTs and boreholes.
  - CPTs are classified with Robertson Ic (water table 1 m, 18 kN/m³).
  - Boreholes (BRO BHR-GT/P/G and DINO Boormonsterprofiel) are coded sand / silty sand / silt / clay / peat.
- **E:** clay + peat thickness in the top 10 m (Ic ≥ 2.95).

**Subsurface data coverage:**
- **Deventer:** 57 CPTs and 145 boreholes (BRO within 200-300 m of the track, plus DINO). Coverage is dense at about 1,000-2,800 m and sparse elsewhere.
- **Dronten:** 6 CPTs and 27 boreholes (3 BRO + DINO). The boreholes cover ~600 m to the end of the line but are shallow (about 1.5-2.5 m), mostly clay over sand. The first 600 m (fast-sinking C3) has none.
- **GeoTOP:** unusable. The national model has no data around either site (all NaN).
- **Bodemkaart:** the PDOK WFS attempt returned nothing.
- **Geo-electric (VES):** the 5 soundings near Deventer are 490-980 m from the track and uniform (30-40 Ωm), so they were dropped from the figure.

**Soft-layer thickness against InSAR:**
- **Deventer:** thickness is highest in C4, the embankment crest (median ~1.3 m, against 0-0.7 m in the other clusters). Spearman ρ with InSAR is 0.16 (p = 0.014). The -5 mm/yr dip at ~3,100 m has no borehole inside it.
- **Dronten:** ρ = 0.34 (p = 0.057), 33 points. Weak and not significant. Median thickness is 1.5 m in C1 and 0 m in C3, but the boreholes only reach ~2 m.

## 7. Overall conclusions

1. Geometry and environment cluster the track into physically sensible, contiguous section types: standard track, raised track, slopes, and embankment crest.
2. The clusters do **not** explain the InSAR variation at Deventer (η² 1-3 %, below the null in every subset). At Dronten, C2 and C3 coincide with the faster-subsiding stretch.
3. The embankment crest (C4) is the one robust result at Deventer: it is found by every AHN or Heli subset, it has the least subsidence, and it has the thickest soft layer.
4. Geometry from the two AHN epochs is nearly as informative as the full multi-sensor set, so costly MLS or Heli data are not needed for the section typing.
5. Subsurface evidence is too sparse to say whether soft layers drive the InSAR signal, especially at Dronten, where boreholes are only ~2 m deep and miss the first 600 m.

## 8. Open points

- Decide which analysis variant is the main one (robust or mean/std scaling, smoothed or unsmoothed).
- Run the smoothed subset loop.
- Deeper soil data for Dronten, especially the first 600 m.
- Test clay thickness per cluster.
- Add maps for continuous soil coverage (Bodemkaart, geomorphology).
- Add the clustering and subsurface sections to `FINDINGS.md`.

Earlier results (sensor transfer, anomalies, InSAR prediction, heli changes) are in `FINDINGS.md`.
