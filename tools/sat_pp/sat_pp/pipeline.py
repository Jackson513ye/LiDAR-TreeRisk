"""
Pipeline orchestrator — calls steps 1–7 in sequence.

Can be used programmatically::

    from sat_pp.pipeline import run_pipeline
    run_pipeline(sat_laz="data/sat_out.laz", ...)

Or via the CLI (see :mod:`sat_pp.cli`).
"""

from __future__ import annotations

import time

import numpy as np

from sat_pp.geometry import compute_instance_stats
from sat_pp.steps.s1_extract import extract_and_dedup
from sat_pp.steps.s2_building import building_filter
from sat_pp.steps.s3_anchors import anchor_detection
from sat_pp.steps.s4_wallpole import wallpole_filter
from sat_pp.steps.s5_merge import merge_instances
from sat_pp.steps.s6_match import match_trees
from sat_pp.steps.s6b_roi_clip import roi_clip
from sat_pp.steps.s7_export import export


def run_pipeline(
    *,
    sat_laz: str,
    bag_dir: str,
    tree_geojson: str,
    results_dir: str = "output",
    enable_wallpole_filter: bool = False,
    roi_kml: str | None = None,
) -> None:
    """Execute the full 7-step pipeline.

    Parameters
    ----------
    sat_laz : str
        Path to the SegmentAnyTree output LAZ (must contain ``PredSemantic``
        and ``PredInstance`` extra dimensions).
    bag_dir : str
        Directory containing 3DBAG OBJ tiles (``*/*-LoD12-3D.obj``).
    tree_geojson : str
        Path to the tree-inventory GeoJSON (each feature needs an ``ID``
        property and coordinates).
    results_dir : str
        Where to write output files (created if it doesn't exist).
    enable_wallpole_filter : bool
        If ``True``, run the optional pole/wall removal step before merging.
    roi_kml : str | None
        Optional KML file defining the study area boundary.  Instances not
        fully contained within this polygon are removed after matching.
    """
    t0 = time.time()
    print("=" * 60)
    print("TREE POINT CLOUD PIPELINE  (sat_pp)")
    print("=" * 60)
    print(f"  SaT LAZ:           {sat_laz}")
    print(f"  3DBAG dir:         {bag_dir}")
    print(f"  Tree GeoJSON:      {tree_geojson}")
    print(f"  Results dir:       {results_dir}")
    print(f"  Wall/pole filter:  {'ON' if enable_wallpole_filter else 'OFF'}")
    print(f"  ROI KML:           {roi_kml or '(none)'}")
    print()

    # Step 1
    x, y, z, inst = extract_and_dedup(sat_laz)

    # Step 2
    x, y, z, inst = building_filter(x, y, z, inst, bag_dir)

    # Step 3
    stats, strong = anchor_detection(x, y, z, inst)

    # Step 4 (optional)
    if enable_wallpole_filter:
        unique_ids = np.unique(inst)
        stats = compute_instance_stats(
            x, y, z, inst, unique_ids, with_slices=True
        )
        x, y, z, inst, stats, strong = wallpole_filter(
            x, y, z, inst, stats, strong
        )

    # Step 5
    x, y, z, inst, strong = merge_instances(x, y, z, inst, stats, strong)

    # Step 6
    (
        tree_ids, tree_x, tree_y, tree_props_list, radii,
        inst_to_tree, tree_to_insts, matched_trees, unmatched_trees,
        inst_sizes,
    ) = match_trees(x, y, z, inst, tree_geojson)

    # Step 6b (optional ROI clip)
    if roi_kml:
        (
            x, y, z, inst,
            inst_to_tree, tree_to_insts,
            matched_trees, unmatched_trees, inst_sizes,
        ) = roi_clip(
            x, y, z, inst, roi_kml,
            inst_to_tree, tree_to_insts,
            matched_trees, unmatched_trees, inst_sizes,
        )

    # Step 7
    export(
        x, y, z, inst, results_dir,
        tree_ids, tree_x, tree_y, tree_props_list, radii,
        inst_to_tree, tree_to_insts, matched_trees, unmatched_trees,
        inst_sizes,
    )

    print("\n" + "=" * 60)
    print(f"PIPELINE COMPLETE — total time: {time.time() - t0:.1f}s")
    print("=" * 60)
