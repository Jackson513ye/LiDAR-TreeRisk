"""
Step 6 — Match point-cloud instances to real tree positions via expanding
cylinders.
"""

from __future__ import annotations

import json
import time

import numpy as np
from scipy.spatial import cKDTree

from sat_pp import config as C


def match_trees(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    inst: np.ndarray,
    tree_geojson_path: str,
):
    """Match instances to a tree inventory GeoJSON.

    The inventory must contain features with an ``ID`` property and
    coordinates either in ``properties.X / Y`` or in ``geometry.coordinates``.

    Returns
    -------
    A tuple of ten objects — see the code for details.
    """
    print("\n" + "=" * 60)
    print("STEP 6: Match instances to tree positions")
    print("=" * 60)
    t = time.time()

    # ---- load tree inventory ----
    with open(tree_geojson_path) as f:
        gj = json.load(f)

    tree_ids_l: list[int] = []
    tree_x_l: list[float] = []
    tree_y_l: list[float] = []
    tree_props_list: list[dict] = []

    for feat in gj["features"]:
        p = feat["properties"]
        geom = feat["geometry"]
        tree_ids_l.append(int(p["ID"]))
        if "X" in p and "Y" in p:
            tree_x_l.append(p["X"])
            tree_y_l.append(p["Y"])
        else:
            tree_x_l.append(geom["coordinates"][0])
            tree_y_l.append(geom["coordinates"][1])
        tree_props_list.append(p)

    tree_x = np.array(tree_x_l)
    tree_y = np.array(tree_y_l)
    tree_ids = np.array(tree_ids_l)
    n_trees = len(tree_ids)
    print(f"  Tree inventory: {n_trees} trees")

    unique_insts = np.unique(inst)
    print(f"  Point cloud instances: {len(unique_insts)}, {len(x):,} points")

    # ---- compute effective search radii ----
    tree_coords = np.column_stack([tree_x, tree_y])
    tree_kd = cKDTree(tree_coords)
    dists, _ = tree_kd.query(tree_coords, k=2)
    nn_dist = dists[:, 1]
    radii = np.minimum(C.MATCH_K, nn_dist / 2.0)

    print(
        f"  Search radii: min={radii.min():.2f}m, median={np.median(radii):.2f}m, "
        f"max={radii.max():.2f}m, full-K={np.sum(radii == C.MATCH_K)}"
    )

    # ---- query points within K of each tree ----
    point_kd = cKDTree(np.column_stack([x, y]))
    tree_point_indices = point_kd.query_ball_point(tree_coords, C.MATCH_K)

    # ---- vote: instance → {tree_idx: count} ----
    inst_votes: dict[int, dict[int, int]] = {}
    for ti in range(n_trees):
        r = radii[ti]
        pt_idx = tree_point_indices[ti]
        if len(pt_idx) == 0:
            continue
        pt_idx = np.array(pt_idx)
        d2 = (x[pt_idx] - tree_x[ti]) ** 2 + (y[pt_idx] - tree_y[ti]) ** 2
        valid = pt_idx[d2 <= r**2]
        if len(valid) == 0:
            continue
        uinst, counts = np.unique(inst[valid], return_counts=True)
        for ii, cnt in zip(uinst, counts):
            inst_votes.setdefault(ii, {})[ti] = int(cnt)

    # ---- assign: instance → best tree ----
    inst_sizes = {uid: int(np.sum(inst == uid)) for uid in unique_insts}
    inst_to_tree: dict[int, int] = {}
    tree_to_insts: dict[int, list[int]] = {}
    skipped = 0

    for inst_id, votes in inst_votes.items():
        best_tree = max(votes, key=votes.get)  # type: ignore[arg-type]
        if votes[best_tree] / inst_sizes.get(inst_id, 1) < C.MATCH_MIN_FRAC:
            skipped += 1
            continue
        inst_to_tree[inst_id] = best_tree
        tree_to_insts.setdefault(best_tree, []).append(inst_id)

    matched_insts = set(inst_to_tree.keys())
    unmatched_insts = set(unique_insts) - matched_insts
    matched_trees = set(tree_to_insts.keys())
    unmatched_trees = set(range(n_trees)) - matched_trees

    print(f"  Skipped (< {C.MATCH_MIN_FRAC * 100:.0f}%): {skipped}")
    print(f"  Matched instances: {len(matched_insts)} / {len(unique_insts)}")
    print(f"  Matched trees: {len(matched_trees)} / {n_trees}")
    print(f"  Unmatched trees: {len(unmatched_trees)}")
    print(f"  Step 6 time: {time.time() - t:.1f}s")

    return (
        tree_ids,
        tree_x,
        tree_y,
        tree_props_list,
        radii,
        inst_to_tree,
        tree_to_insts,
        matched_trees,
        unmatched_trees,
        inst_sizes,
    )
