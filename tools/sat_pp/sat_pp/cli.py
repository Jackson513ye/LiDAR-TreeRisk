"""
Command-line interface for ``sat-pp``.

Usage::

    sat-pp --sat-laz data/sat_out.laz \\
           --bag-dir data/3DBAG \\
           --tree-geojson data/trees.geojson \\
           --results-dir output/

    # or via module:
    python -m sat_pp --sat-laz ...
"""

from __future__ import annotations

import argparse

from sat_pp.pipeline import run_pipeline


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="sat-pp",
        description=(
            "SegmentAnyTree Post-Processing: from SaT LAZ output to "
            "matched individual-tree point clouds."
        ),
    )
    parser.add_argument(
        "--sat-laz", required=True,
        help="Path to the SaT output LAZ file.",
    )
    parser.add_argument(
        "--bag-dir", required=True,
        help="Directory containing 3DBAG LoD1.2 OBJ tiles.",
    )
    parser.add_argument(
        "--tree-geojson", required=True,
        help="Tree inventory GeoJSON (EPSG:28992, with ID property).",
    )
    parser.add_argument(
        "--results-dir", default="output",
        help="Output directory (default: output/).",
    )
    parser.add_argument(
        "--enable-wallpole-filter", action="store_true",
        help="Enable the optional pole/wall removal step.",
    )
    parser.add_argument(
        "--roi-kml", default=None,
        help="KML file defining the study area. Instances not fully inside are removed after matching.",
    )
    args = parser.parse_args(argv)

    run_pipeline(
        sat_laz=args.sat_laz,
        bag_dir=args.bag_dir,
        tree_geojson=args.tree_geojson,
        results_dir=args.results_dir,
        enable_wallpole_filter=args.enable_wallpole_filter,
        roi_kml=args.roi_kml,
    )
