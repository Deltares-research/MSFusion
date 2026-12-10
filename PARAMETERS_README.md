# Parameter README – `Deventer_ET_fusion.gpkg`

One layer, `cross_sections`: 1,314 LineStrings, EPSG:28992 (RD New). Each is a 15 m cross-track line centred on the track, one every 5 m (6.57 km). 286 columns: 5 identity/geometry, 19 environment, 3 point-cloud blocks (AHN4, AHN6, MLS) and 64 InSAR columns (8 sources x 8 statistics). Statistics are aggregated over the section footprint (about 5 m along x 15 m across).

## A. Identity and geometry
| Column | Meaning |
|---|---|
| `section_id` | Section ID |
| `chainage_m` | Distance along the track (m) |
| `s_start_m`, `s_end_m` | Along-track window summarised by the section |
| `geometry` | 15 m cross-track line |

## B. Environment (`env_*`)
| Column | Meaning |
|---|---|
| `env_glg_left`, `env_glg_center`, `env_glg_right` | Mean lowest groundwater level (GLG) at the left, centre and right of the section |
| `env_glg_min`, `env_glg_max`, `env_glg_range` | Minimum, maximum and spread of GLG across the section |
| `env_glg_n_valid` | Number of valid GLG samples |
| `env_soil_5m_left/center/right` | GeoTOP soil class at 5 m depth |
| `env_soil_5m_dominant` | Most frequent soil class at 5 m depth |
| `env_soil_5m_heterogeneous` | Whether more than one soil class occurs at 5 m depth |
| `env_soil_5m_n_valid` | Number of valid soil samples at 5 m depth |
| `env_soil_12m_*` | Same set of columns for 12 m depth |

## C. Point-cloud blocks
Three blocks with identical columns: `ahn4_*` (AHN4 airborne laser), `ahn6_*` (AHN6 airborne laser), `mls_*` (mobile laser scanning).

| Column pattern | Meaning |
|---|---|
| `*_n_points` | Number of points in the section (density) |
| `*_z_median`, `*_z_p10`, `*_z_p90`, `*_z_std` | Height distribution (m). p10-p90 is the height spread |
| `*_intensity_median` | Median laser return intensity (surface/material) |
| `*_valid_fraction_r050cm`, `*_r100cm` | Share of points with enough neighbours within 0.5 m / 1 m |
| `*_median_neighbors_*` | Median neighbour count (local density) |
| `*_edge_fraction_*` | Share of points at the edge of the footprint |
| `*_capped_fraction_*` | Share of points whose neighbour count hit the search cap |
| `*_roughness_m_*` | Local plane-fit residual (surface roughness, m) |
| `*_signed_plane_residual_m_*` | Signed offset from the local plane (bump/dip) |
| `*_verticality_*` | How vertical the local surface normal is |
| `*_planarity_*`, `*_linearity_*`, `*_anisotropy_*`, `*_omnivariance_*`, `*_eigenentropy_*`, `*_surface_variation_*` | Standard 3D shape descriptors from the local covariance eigenvalues |
| `*_eig1_*`, `*_eig2_*`, `*_eig3_*` | Raw covariance eigenvalues |

Suffix rules:
- `_r050cm` / `_r100cm`: neighbourhood radius (0.5 m or 1 m).
- `_median` / `_std`: median or spread of that descriptor over the points in the section.

## D. InSAR (`insar_<track>_VV_<period>_*`)
Sources: tracks `015_0310_IW1`, `037_0763_IW2`, `037_0764_IW2`, `088_0309_IW2`, each for periods `2019_2023` and `2020_2024`. EGMS points are assigned to sections; velocities are line-of-sight, in mm/yr.

| Suffix | Meaning |
|---|---|
| `_n_points` | EGMS points assigned to the section |
| `_n_velocity_valid` | Of those, how many have a valid velocity |
| `_median_distance_m` | Median distance of the points to the section |
| `_velocity_median`, `_mean`, `_std`, `_p10`, `_p90` | Velocity statistics (mm/yr) |

## E. Derived tables (not in the gpkg)
- **`Deventer_ET_profiles.csv.gz`:** per-section cross-profile bins (0.25 m wide, 60 bins) of the same point-cloud statistics.
- **`Deventer_ET_fusion_heli.gpkg`:** adds heli epochs 2020, 2024 and 2026 as `heli<year>_*` columns with the same statistics.
- **Derived columns in `work/sections_features.csv`:**
  - `*_zrel_core/mid/outer`: height relative to the section median
  - `*_rough_*`, `*_dens_*`: roughness and density per zone
  - `*_zrel_asym`: left-right asymmetry
  - `*_crown_slope`: crown slope
  - `*_empty_bins`: empty bins
  - `d_*`, `ahn_dz_core`: differences between sources

## Caveats
- Section statistics average over the 15 m footprint, so they hide local features.
- Catenary masts inflate `z_std` and roughness in AHN/MLS.
- Section InSAR values are aggregates. The raw per-point data are the EGMS CSVs.
- EGMS height datums are inconsistent between datasets.
