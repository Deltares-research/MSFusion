# Can we group railway sections by how they look, and does that explain how they move?

A plain-language summary for engineers. Sites: Deventer (~6.6 km of track) and Dronten (~2.9 km). Technical details are in `README_PCA_clustering.md`.

## 1. The question

We have many measurements of the track and its surroundings: laser-scan height models (AHN4, AHN6), mobile laser scanning (MLS), helicopter point clouds, and groundwater and soil maps. We also have satellite radar (InSAR), which measures how the ground moves in mm/year.

Two questions:
1. Can the track be split automatically into a few **section types** from the shape of the ground and the environment alone?
2. Do those section types **move differently** according to InSAR?

InSAR was deliberately **kept out** of the grouping. It is only used afterwards as an independent check. If the groups still differ in movement, the groups mean something physical.

## 2. What we did

1. The track was cut into 5 m sections. For each section we described the cross-section: height profile, slopes, roughness, flatness, ditches and shoulders.
2. We added the environment: groundwater level, soil and similar.
3. PCA squeezes these many numbers into a few combined "shape" indicators. Clustering then groups sections that look alike (k-means, with unusual sections set aside as outliers).
4. We compared the groups with InSAR. Along the track we plotted the pooled InSAR velocity of all satellite sources together.
5. We repeated the grouping with only some of the data (AHN4 only, MLS only, helicopter only, and so on) to see what each source contributes.
6. We added subsurface information (CPT soundings and borehole descriptions from BRO and DINO) to see whether soft clay or peat lines up with the movement.

## 3. The section types

**Deventer (4 types plus outliers)**

| Type | What it is | Typical InSAR movement (mm/yr, negative = sinking) |
|---|---|---|
| C1 | Standard at-grade track | -1.2 |
| C2 | Raised track, deep groundwater | -1.3 |
| C3 | Slopes with vegetation / structures | -1.3 |
| C4 | High embankment crest | -0.9 |
| Outliers (46 sections) | Unusual sections (works, structures) | -1.1 |

The whole line averages -1.1 mm/yr.

**Dronten (3 types plus outliers):** movement is -1.2 mm/yr for C1, -2.9 for C2 and -2.6 for C3. Dronten values are measured along the satellite's line of sight, not purely vertical.

## 4. Results

1. **The grouping works as engineering.** The types are physically sensible, and they form continuous stretches along the track.
2. **The groups barely explain the movement at Deventer.** Cluster membership accounts for only about 1-3 % of the variation in InSAR velocity, no more than chance would give. Most of the InSAR variation happens *within* a section type, not between types.
3. **There is one clear exception: the high embankment crest (C4).** It moves least (about 0.3 mm/yr less sinking than the rest). It also has the thickest soft layer of clay and peat, with a median of about 1.3 m in the top 10 m, against 0-0.7 m for the other types.
4. **Dronten shows a visible but not statistically distinct link.** The part of the line that sinks 2-3 times faster coincides with clusters C2 and C3, but this is one broad stretch: the share of InSAR variance explained (28 %) equals what contiguous blocks give by chance (28 %). The soil data are only weakly consistent with this (see point 8).
5. **The strongest sinking spot is not captured.** At Deventer, about -5 mm/yr near chainage 3,100 m, no section type picks it up and there is no borehole there.
6. **The two laser-scan height models are nearly enough.** Using only AHN4 + AHN6 (the two height-model epochs) plus the environment reproduces the full grouping closely. The helicopter-only and MLS-only groupings differ a lot from it. Expensive data are therefore not needed to identify section types.
7. **Groundwater agreement comes mostly from the environment inputs**, not from the shape of the ground.
8. **Soil data are too thin to conclude much.** Deventer has 57 CPTs and 145 boreholes, mainly between 1,000 and 2,800 m. Dronten has 6 CPTs and 27 boreholes, but the boreholes are only about 2 m deep and none lies in the first 600 m (the fastest-sinking part). Soft-layer thickness and InSAR have a weak relation at Deventer (correlation 0.16, p = 0.014) and a weak, not significant one at Dronten (0.34, p = 0.06).

## 5. What this means in practice

- **Use the section types for screening**, for example to see where embankments, slopes and standard track are and to plan inspections and monitoring. They are not a movement predictor.
- **Do not use them alone to predict settlement.** Surface shape tells us little about how fast the ground sinks.
- **Use InSAR directly** for movement. It carries information the shape data do not.
- **Embankment crests are the stable type** at Deventer. Soft clay and peat are most likely to matter where they are thick, but we cannot show that from the current data.
- **Dronten's fast-sinking stretch** is worth a closer look, since the section types agree with it.

## 6. Limits (be careful with the above)

- Satellite points are sparse (about 4 per 5 m section), and their quality varies between satellite tracks.
- Dronten soil observations are shallow (about 2 m) and absent from the first 600 m.
- The GeoTOP 3D soil model has no data at either site. The Bodemkaart soil map could not be retrieved.
- Boreholes are described by people; CPT soil types are estimated from cone-test correlations. Both are approximate.
- Some choices (smoothing, number of groups) change the exact clusters, though not the main messages.
- Correlation is not cause. A match between soil and movement would still need checking.

## 7. Recommended next steps

1. Get deeper soil data for Dronten (especially the first 600 m) and more soundings near the fast-sinking stretch at Deventer (~3,100 m).
2. Check the strongest InSAR sinking spots on site, or against asset and maintenance records.
3. Test whether clay thickness differs between section types.
4. Use InSAR time series (seasonal and accelerating behaviour), which may separate groundwater from settlement effects.
5. Agree on one "official" version of the analysis before reporting.

## 8. Where to look

- Main picture per site: `clustering_figures\<site>\16_clusters_and_global_insar_trend.png`. It shows the section types, the pooled InSAR line, the satellite points and the soil data along the track.
- The data-source comparison: `clustering_figures_subsets\summary\subset_comparison.png`.
