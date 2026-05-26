"""
Prepare SegmentAnyTree (SaT) inputs:
  for each ROI in ahn5/roi{1,2,3}/:
    1. clip & merge LAZ tiles to ROI polygon (uses sat_pp.preprocess.clip_merge)
    2. filter to AHN classification 1+2 (uses sat_pp.preprocess.filter_class)
    3. write ahn5/sat_input/ahn5_roi{N}_class1_2.laz

Pre-req: run kml_to_roi_geojson.py first to produce roi{1,2,3}_rd.geojson.
"""

from __future__ import annotations

from pathlib import Path

from sat_pp.preprocess.clip_merge import clip_and_merge
from sat_pp.preprocess.filter_class import filter_classification

ROOT = Path("/Volumes/Elements/thesis_data")
AHN_DIR = ROOT / "ahn5"
OUT_DIR = AHN_DIR / "sat_input"

ROIS = ["roi1", "roi2", "roi3"]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for roi in ROIS:
        print(f"\n===== {roi.upper()} =====")
        tile_dir = AHN_DIR / roi
        tiles = sorted(
            str(p) for p in tile_dir.glob("*.LAZ") if not p.name.startswith("._")
        )
        if not tiles:
            print(f"  [skip] no LAZ tiles in {tile_dir}")
            continue
        roi_geojson = OUT_DIR / f"{roi}_rd.geojson"
        if not roi_geojson.exists():
            raise FileNotFoundError(
                f"{roi_geojson} missing — run kml_to_roi_geojson.py first"
            )

        merged = OUT_DIR / f"_{roi}_merged.laz"
        final = OUT_DIR / f"ahn5_{roi}_class1_2.laz"

        print(f"  tiles: {[Path(t).name for t in tiles]}")

        # 1. clip & merge
        clip_and_merge(
            tiles=tiles,
            roi_geojson=str(roi_geojson),
            output=str(merged),
        )

        # 2. classification filter
        filter_classification(
            input_laz=str(merged),
            output_laz=str(final),
            keep_classes=[1, 2],
        )

        # 3. clean up intermediate
        if merged.exists():
            merged.unlink()
            print(f"  removed intermediate {merged.name}")

        size_mb = final.stat().st_size / 1e6
        print(f"  ✓ {final.name}  ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
