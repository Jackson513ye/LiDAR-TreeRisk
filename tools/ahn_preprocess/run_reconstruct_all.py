"""
Run compute_tree_params + reconstruct_crowns for ROI1/2/3 with uniform LAD.

Per ROI:
  - PLY dir : satpp_output/<roi>/individual_trees/
  - Inventory : inventory/trees_<roi>.geojson
  - tree_parameters.csv → satpp_output/<roi>/tree_parameters.csv
  - crowns/  → satpp_output/<roi>/crowns/   (.ply + .stl + lad_results.json)

LAD is forced to UNIFORM_LAD_VALUE (env var RECONSTRUCT_UNIFORM_LAD) so that
every tree gets LAD = 1.0 m²/m³ and Darcy-Forchheimer f = 2·Cd·LAD = 0.4 1/m
(d = 0). Cd is the script default (0.2).
"""

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path

ROOT = Path("/Volumes/Elements/thesis_data")
SATPP_OUT = ROOT / "satpp_output"
INV_DIR = ROOT / "inventory"

ROIS = ["roi1", "roi2", "roi3"]

UNIFORM_LAD_VALUE = "1.0"   # m²/m³

# Make tools/ahn_preprocess importable
sys.path.insert(0, str(ROOT / "tools" / "ahn_preprocess"))


def run_compute_params(roi: str) -> Path:
    """Override globals in compute_tree_params and call its main()."""
    import compute_tree_params as ctp

    importlib.reload(ctp)  # fresh module state

    ply_dir = SATPP_OUT / roi / "individual_trees"
    geojson = INV_DIR / f"trees_{roi}.geojson"
    out_csv = SATPP_OUT / roi / "tree_parameters.csv"

    ctp.INDIVIDUAL_TREES_DIR = ply_dir
    ctp.GEOJSON_PATH = geojson
    ctp.OUTPUT_CSV = out_csv
    ctp.PLOT_DIAGNOSTICS = False  # skip 600+ plots per ROI
    ctp.DIAG_DIR = SATPP_OUT / roi / "tree_diagnostics"

    print(f"\n--- compute_tree_params: {roi} ---")
    ctp.main()
    return out_csv


def run_reconstruct(roi: str, params_csv: Path) -> Path:
    """Override globals in reconstruct_crowns and call its main()."""
    import reconstruct_crowns as rc

    importlib.reload(rc)  # picks up RECONSTRUCT_UNIFORM_LAD env var

    ply_dir = SATPP_OUT / roi / "individual_trees"
    out_dir = SATPP_OUT / roi / "crowns"

    # Override the paths that rc.main() builds from base_dir:
    def patched_main():
        out_dir.mkdir(parents=True, exist_ok=True)
        tree_params = rc.load_tree_params(params_csv)
        rc.log.info(f"Loaded {len(tree_params)} tree params from {params_csv.name}")
        rc.log.info(f"UNIFORM_LAD = {rc.UNIFORM_LAD}  Cd = {rc.DRAG_CD}")

        ply_files = sorted(
            p for p in ply_dir.glob("tree_*.ply")
            if not p.name.startswith("._")
        )
        rc.log.info(f"Found {len(ply_files)} PLY files in {ply_dir}")

        results = []
        failed = 0
        for i, ply_path in enumerate(ply_files):
            r = rc.process_single_tree(
                ply_path, tree_params, out_dir, enriched_dir=None
            )
            if r is not None:
                results.append(r)
            else:
                failed += 1
            if (i + 1) % 100 == 0:
                rc.log.info(f"  {i + 1}/{len(ply_files)}  ok={len(results)} fail={failed}")

        # write summary JSON
        import json
        import numpy as np
        summary = {
            "roi": roi,
            "total_trees": len(ply_files),
            "successful": len(results),
            "failed": failed,
            "method": {
                "crown_geometry": "CGAL Alpha Wrapping",
                "LAD_method": "uniform (forced)",
                "parameters": {
                    "alpha_wrap_ralpha": rc.RALPHA,
                    "alpha_wrap_roffset": rc.ROFFSET,
                    "uniform_LAD_m2_m3": rc.UNIFORM_LAD,
                    "drag_cd": rc.DRAG_CD,
                },
            },
            "trees": results,
        }
        if results:
            lads = [r["LAD_m2_m3"] for r in results]
            fs = [r["f_inertial_m1"] for r in results]
            summary["statistics"] = {
                "LAD_mean": float(np.mean(lads)),
                "f_mean": float(np.mean(fs)),
            }
        out_json = out_dir / "lad_results.json"
        with open(out_json, "w") as f:
            json.dump(summary, f, indent=2)
        rc.log.info(f"Wrote {out_json}")

    print(f"\n--- reconstruct_crowns: {roi} ---")
    patched_main()
    return out_dir


def main() -> None:
    # Force uniform LAD via env var (read on reconstruct_crowns import/reload)
    os.environ["RECONSTRUCT_UNIFORM_LAD"] = UNIFORM_LAD_VALUE

    for roi in ROIS:
        ply_dir = SATPP_OUT / roi / "individual_trees"
        if not ply_dir.exists():
            print(f"[skip] {ply_dir} missing")
            continue
        params_csv = run_compute_params(roi)
        run_reconstruct(roi, params_csv)


if __name__ == "__main__":
    main()
