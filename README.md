# et-ms-fusion

Multi-scale fusion of track and surroundings data for two railway sites, Deventer (~6.6 km) and Dronten (~2.9 km). Laser-scan height models (AHN4, AHN6), mobile laser scanning (MLS), helicopter point clouds, groundwater/soil maps and subsurface data (CPT, boreholes) are cut into 5 m sections. We test whether sections can be grouped by their shape and environment, and whether those groups (or epoch changes) explain InSAR ground movement. InSAR is only used as an independent check, never as a clustering input.

## Layout

All code is in `src/<experiment>/` (namespace packages, no `__init__.py`). Scripts are listed in run order.

| Folder | Purpose | Scripts | Main outputs |
|---|---|---|---|
| `src/common` | Shared helpers (paths, plotting, feature loading, CV, CPT interpolation) | `cl_common`, `reg_cv`, `cpt_interp` | none |
| `src/fusion_baseline` | Dataset build, signatures/anomalies, InSAR prediction, sensor transfer | `s1_build_dataset`, `s2_signatures`, `s3_insar_model`, `s4_transfer`, `anom_detect`, `io_plot`, `pred_plot`, `plot_prep`, `explore_gpkg` | `work\`, `outputs\`, `clustering_figures\regression_cv`, `clustering_figures\anomaly` |
| `src/insar` | Satellite (PS) cleaning, features, models, noise ceiling | `ps_build`, `ps_clean`, `ps_features`, `ps_model`, `insar_scatter`, `insar_track_compare`, `inspect_points`, `noise_ceiling` | `work\`, `outputs\` |
| `src/heli` | Helicopter point clouds: download, sampling, offset, vegetation mask | `dl_georizon`, `dl_georizon_p`, `build_gpkg_heli`, `sample_heli`, `s5_heli`, `heli_offset`, `s6_mask`, `s7_masked`, `plot_heli` | `work\`, `outputs\` |
| `src/epoch_change` | Epoch change + environment vs InSAR displacement | `chg_build`, `chg_tests`, `chg_figs` | `work\chg_*.csv`, `clustering_figures\insar_change\` |
| `src/clustering` | PCA, clustering and InSAR validation | `cl_step1`, `cl_step2`, `cl_step3`, `cl_step4`, `cl_step5`, `cl_step5b`, `cl_step11`, `cl_step6`, plus `cl_*` variants, `pca_insar`, `pca_demo_iris`, `run_subsets`, `run_smoothed`, `sub_features`, `summarize_subsets` | `clustering_figures\`, `clustering_figures_subsets\`, `clustering_figures_smoothed\`, `work_sub\`, `work_smoothed\`, `pca_demo\` |
| `src/dronten` | Dronten-specific exploration and PS model | `dr_explore`, `dr_points` | `work\`, `outputs\` |
| `src/soil` | CPT, GeoTOP, borehole downloads and subsurface features for TabPFN | `cpt_download`, `geotop_download`, `geolab_query`, `bro_objects`, `tabpfn_build_insar`, `tabpfn_build_points`, `tabpfn_soil` | `cpt\`, `geotop\`, `dino\`, `outputs\` |
| `src/reporting` | Slide deck | `make_ppt`, `build_presentation` | `presentation\` |

## Running

Run from the repo root as modules:

```
python -m src.fusion_baseline.s1_build_dataset
python -m src.clustering.cl_step2
python -m src.clustering.run_subsets --smooth
```

`run_subsets` and `run_smoothed` start the `cl_*` steps themselves via `python -m src.clustering.<step>`.

## Data

Data and result folders (`work*`, `outputs`, `cpt`, `dino`, `newpc`, `pca_demo`, `clustering_figures*`, `backup_robust_scaling`, `presentation`, `.venv`, `.env`) live at the repo root, are not tracked, and are written by the scripts. Raw inputs on `P:\` are also not part of the repository.

## Docs

- [`docs/SUMMARY_for_engineers.md`](docs/SUMMARY_for_engineers.md): plain-language summary
- [`docs/README_PCA_clustering.md`](docs/README_PCA_clustering.md): PCA/clustering pipeline and findings
- [`docs/FINDINGS.md`](docs/FINDINGS.md): fusion baseline, helicopter and epoch-change findings
- [`docs/PARAMETERS_README.md`](docs/PARAMETERS_README.md): parameters
