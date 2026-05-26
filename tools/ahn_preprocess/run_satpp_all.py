"""
Run sat_pp pipeline on all 3 ROIs.

Inputs (per ROI):
  SaToutput/ahn5_roi{N}_class1_2_out.laz   ← SaT predictions
  3dbag/roi{N}/                             ← LoD1.2 OBJ tiles
  inventory/trees_roi{N}.geojson            ← clipped tree inventory

Output:
  satpp_output/roi{N}/                      ← matched LAZ/PLY/summary
"""

from __future__ import annotations

from pathlib import Path

from sat_pp.pipeline import run_pipeline

ROOT = Path("/Volumes/Elements/thesis_data")
SAT_DIR = ROOT / "SaToutput"
BAG_ROOT = ROOT / "3dbag"
INV_DIR = ROOT / "inventory"
OUT_ROOT = ROOT / "satpp_output"

ROIS = ["roi1", "roi2", "roi3"]


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    for roi in ROIS:
        sat_laz = SAT_DIR / f"ahn5_{roi}_class1_2_out.laz"
        bag_dir = BAG_ROOT / roi
        tree_geojson = INV_DIR / f"trees_{roi}.geojson"
        results_dir = OUT_ROOT / roi

        for p in (sat_laz, bag_dir, tree_geojson):
            if not p.exists():
                raise FileNotFoundError(p)

        print(f"\n##### {roi.upper()} #####")
        run_pipeline(
            sat_laz=str(sat_laz),
            bag_dir=str(bag_dir),
            tree_geojson=str(tree_geojson),
            results_dir=str(results_dir),
            enable_wallpole_filter=False,
            roi_kml=None,
        )


if __name__ == "__main__":
    main()
