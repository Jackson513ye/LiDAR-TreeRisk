"""
Step 6b — Remove instances not fully inside the study-area polygon.

Any instance that has *at least one* point outside the ROI boundary is
discarded entirely (both matched and unmatched).
"""

from __future__ import annotations

import time
import xml.etree.ElementTree as ET

import numpy as np
import pyproj
from shapely.geometry import Polygon
from shapely.prepared import prep


def _parse_kml_polygon_rdnew(kml_path: str) -> Polygon:
    """Parse a KML file and return the polygon in EPSG:28992 (RD New).

    Uses the official RDNAPTRANS2018 transformation via pyproj.
    """
    ns = {"kml": "http://www.opengis.net/kml/2.2"}
    tree = ET.parse(kml_path)
    coords_text = tree.find(".//kml:coordinates", ns).text.strip()

    lonlat = []
    for triplet in coords_text.split():
        lon, lat, *_ = triplet.split(",")
        lonlat.append((float(lon), float(lat)))

    transformer = pyproj.Transformer.from_crs(
        "EPSG:4326", "EPSG:28992", always_xy=True
    )
    xs, ys = transformer.transform(
        [c[0] for c in lonlat], [c[1] for c in lonlat]
    )
    return Polygon(zip(xs, ys))


def roi_clip(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    inst: np.ndarray,
    roi_kml: str,
    inst_to_tree: dict[int, int],
    tree_to_insts: dict[int, list[int]],
    matched_trees: set[int],
    unmatched_trees: set[int],
    inst_sizes: dict[int, int],
):
    """Remove instances that are not fully inside the ROI.

    Returns updated (x, y, z, inst, inst_to_tree, tree_to_insts,
    matched_trees, unmatched_trees, inst_sizes).
    """
    print("\n" + "=" * 60)
    print("STEP 6b: ROI boundary clip")
    print("=" * 60)
    t = time.time()

    polygon = _parse_kml_polygon_rdnew(roi_kml)
    prep_poly = prep(polygon)
    minx, miny, maxx, maxy = polygon.bounds
    print(f"  ROI bounds: ({minx:.1f}, {miny:.1f}) – ({maxx:.1f}, {maxy:.1f})")

    unique_insts = np.unique(inst)
    n_before = len(unique_insts)
    remove_ids: set[int] = set()

    for uid in unique_insts:
        mask = inst == uid
        ix = x[mask]
        iy = y[mask]

        # Fast bbox pre-check: if all points are inside bbox, check polygon
        if (
            ix.min() >= minx
            and ix.max() <= maxx
            and iy.min() >= miny
            and iy.max() <= maxy
        ):
            # All inside bbox — now check if any point is outside polygon
            from shapely.geometry import MultiPoint

            mp = MultiPoint(list(zip(ix, iy)))
            if prep_poly.contains(mp):
                continue  # fully inside
        # At least one point outside ROI → remove
        remove_ids.add(uid)

    if not remove_ids:
        print("  No instances removed (all fully inside ROI)")
        print(f"  Step 6b time: {time.time() - t:.1f}s")
        return (
            x, y, z, inst,
            inst_to_tree, tree_to_insts,
            matched_trees, unmatched_trees, inst_sizes,
        )

    # ── filter points ────────────────────────────────────────────────────
    keep_mask = ~np.isin(inst, list(remove_ids))
    x = x[keep_mask]
    y = y[keep_mask]
    z = z[keep_mask]
    inst = inst[keep_mask]

    # ── update matching bookkeeping ──────────────────────────────────────
    # Remove from inst_to_tree
    removed_matched = set()
    for uid in remove_ids:
        if uid in inst_to_tree:
            removed_matched.add(uid)
            del inst_to_tree[uid]

    # Remove from inst_sizes
    for uid in remove_ids:
        inst_sizes.pop(uid, None)

    # Rebuild tree_to_insts and recompute matched/unmatched trees
    new_tree_to_insts: dict[int, list[int]] = {}
    for uid, tidx in inst_to_tree.items():
        new_tree_to_insts.setdefault(tidx, []).append(uid)
    tree_to_insts = new_tree_to_insts

    matched_trees = set(tree_to_insts.keys())
    all_tree_indices = matched_trees | unmatched_trees
    unmatched_trees = all_tree_indices - matched_trees

    n_after = len(np.unique(inst))
    print(f"  Removed: {len(remove_ids)} instances (not fully inside ROI)")
    print(f"  Remaining: {n_after} instances, {len(x):,} points")
    print(f"  Matched trees after clip: {len(matched_trees)}")
    print(f"  Unmatched trees after clip: {len(unmatched_trees)}")
    print(f"  Step 6b time: {time.time() - t:.1f}s")

    return (
        x, y, z, inst,
        inst_to_tree, tree_to_insts,
        matched_trees, unmatched_trees, inst_sizes,
    )
