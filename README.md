# LiDAR-TreeRisk Reproducibility Bundle

This directory is the prepared repository content for the reproducibility
record of the thesis. It collects the compact inputs, executable scripts,
software records, OpenFOAM setup material and tabular outputs needed to audit
the reported workflow without committing large intermediate simulation or
point-cloud products.

The numerical and modelling specification in the thesis Methodology chapter
is authoritative. Repository configuration is retained to make that workflow
traceable and executable; it is not an alternative specification.

## Included Material

| Area | Content |
| --- | --- |
| `tools/sat_pp/` | `sat_pp` v0.1.0 source and package configuration used after SegmentAnyTree processing. |
| `tools/ahn_preprocess/` | Pre-processing and case-generation scripts required for the recorded workflow. |
| `data/ahn5/sat_input/` and `data/inventory/` | Compact ROI geometry and per-ROI inventory inputs used in matching/pre-processing. |
| `SaT/satpp_output/` | Compact structural outputs and matching records for the three ROIs. |
| `cfd_results/cfd_plotting_code/hpc_setup/` | CFD construction/sampling scripts and wind-point definition/validation records retained for rerun. |
| `cfd_results/cfd9_model_settings/` | Nine compact case configurations. |
| `roi_tree/` | Tree parameter inputs and light geometry needed by result scripts/maps. |
| `FGtest/` | Urban species-parameter input, ForestGALES driver support, and the `fgr` v1.0 documentation/licence/installation record; the package itself is obtained from Forest Research. |
| `risk_analysis/scripts/` | Scripts used for directional exposure, ForestGALES/risk processing and sensitivity analysis. |
| `risk_analysis/results/` | The 13 selected canonical CSV tables reported for reproducibility/supplementary numerical inspection. |

## Release Status

`MANIFEST.md` documents the intended scope. `SOFTWARE_SOURCES.md` records external software identities that
can be fixed to a public source revision without duplicating third-party code.

The canonical CSV tables are included as the reported thesis result record.
