# Release Scope Manifest

This manifest records the material selected for the thesis reproducibility
repository. It is deliberately restricted to material necessary to reproduce
or audit the workflow and numerical results.

## Included Now

| Component | Repository path | Purpose |
| --- | --- | --- |
| `sat_pp` source | `tools/sat_pp/` | Post-SegmentAnyTree processing source and package definition (`v0.1.0`). |
| Pre-processing scripts | `tools/ahn_preprocess/` | Point-cloud/tree preparation and OpenFOAM preparation scripts retained from the workflow. |
| ROI and tree-matching inputs | `data/ahn5/sat_input/`, `data/inventory/` | Compact spatial configuration and tree inventory inputs for the three ROIs. |
| Compact tree outputs | `SaT/satpp_output/roi*/` | Structural parameter tables, species index files and matching summaries; large PLY/LAZ products omitted. |
| CFD scripts/sampling points | `cfd_results/cfd_plotting_code/hpc_setup/` | Case-construction and sampling scripts, sizing records and wind-point definition/validation records. |
| CFD configuration | `cfd_results/cfd9_model_settings/` | Nine compact case configurations. |
| Risk-analysis inputs | `roi_tree/`, `data/KNMI/` | Tree parameter inputs, light building/hull geometry and wind-scenario records. |
| ForestGALES record/input | `FGtest/` | Urban species parameters, driver support, installed-package metadata, licence, author-provided v1.0 documentation and installation instructions; the package binary is acquired from Forest Research. |
| External dependency record | `SOFTWARE_SOURCES.md` | Fixed CFTree/AlphaWrap identity and ForestGALES distribution/package status. |
| Analysis scripts | `risk_analysis/scripts/` | Final analysis chain used for the thesis tables and supplementary numerical results. |
| Selected numerical outputs | `risk_analysis/results/` | Canonical CSV result tables included as the reported thesis numerical record. |

## Canonical Output Tables Included

The staged results include:

- `tree_directional_exposure.csv`
- `trees_input_all_rois.csv`
- `tree_cws_2H.csv`
- `tree_risk_meanwind_summary.csv`
- `scenario_wind_gust_factors.csv`
- `tree_risk_gust_summary.csv`
- `roi2_neighbourhood_label_consistency_summary.csv`
- `threshold_actionable_overlap_all_rois.csv`
- `threshold_label_sensitivity_summary_all_rois.csv`
- `morris_sample_60_trees.csv`
- `morris13_equalrange_design.csv`
- `morris13_equalrange_ranking.csv`
- `morris13_equalrange_invalid_trajectory_summary.csv`
