"""
Step 5 — Two-phase instance merge.
"""

from __future__ import annotations

import time

import numpy as np
from shapely.geometry import Point

from sat_pp import config as C
from sat_pp.geometry import build_hull_poly, compute_instance_stats


def merge_instances(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    inst: np.ndarray,
    stats: dict,
    strong: set,
):
    """Two-phase merge: non-anchors → anchors, then non-anchors ↔ non-anchors.

    Returns
    -------
    x, y, z : ndarray
        Unchanged coordinates (no points removed).
    inst : ndarray
        Updated instance labels.
    strong : set
        Anchor set (unchanged).
    """
    print("\n" + "=" * 60)
    print("STEP 5: Instance merge")
    print("=" * 60)
    t = time.time()

    unique_ids = np.unique(inst)

    # refresh stats (sizes may have changed after wallpole filter)
    stats = compute_instance_stats(x, y, z, inst, unique_ids)

    # ---- Phase A: non-anchor → anchor ----
    anchor_hulls: dict = {}
    for iid in strong:
        if iid not in stats:
            continue
        s = stats[iid]
        mask = inst == iid
        anchor_hulls[iid] = build_hull_poly(
            x[mask], y[mask], s["cx"], s["cy"], C.MERGE_HULL_BUFFER
        )

    non_anchor = set(unique_ids) - strong
    print("  Phase A: non-anchors → anchors")

    merge_map: dict = {}
    anchor_list = sorted(strong)

    for nid in sorted(non_anchor, key=lambda i: stats[i]["n"]):
        ns = stats[nid]
        centroid = Point(ns["cx"], ns["cy"])
        best_anchor, best_dist = None, float("inf")

        for aid in anchor_list:
            a_s = stats[aid]
            dist = ((ns["cx"] - a_s["cx"]) ** 2 + (ns["cy"] - a_s["cy"]) ** 2) ** 0.5
            if dist > C.MERGE_ANCHOR_DIST:
                continue
            if ns["z_max"] < a_s["z_min"] or ns["z_min"] > a_s["z_max"]:
                continue
            if not anchor_hulls[aid].contains(centroid):
                continue
            if dist < best_dist:
                best_dist = dist
                best_anchor = aid

        if best_anchor is not None:
            merge_map[nid] = best_anchor

    print(f"    Merged: {len(merge_map)}")

    inst_merged = inst.copy()
    for old_id, new_id in merge_map.items():
        inst_merged[inst_merged == old_id] = new_id

    remaining_non_anchor = non_anchor - set(merge_map.keys())
    print(f"    Remaining non-anchors: {len(remaining_non_anchor)}")

    # ---- Phase B: non-anchor ↔ non-anchor (size ratio < threshold) ----
    print("  Phase B: non-anchors ↔ non-anchors")
    total_b = 0
    iteration = 0

    while True:
        iteration += 1
        remaining_ids = np.unique(inst_merged)
        na_remaining = sorted(
            set(remaining_ids) - strong,
            key=lambda i: -int(np.sum(inst_merged == i)),
        )

        if len(na_remaining) < 2:
            break

        na_stats: dict = {}
        for iid in na_remaining:
            mask = inst_merged == iid
            ix, iy, iz = x[mask], y[mask], z[mask]
            n = int(mask.sum())
            if n == 0:
                continue
            na_stats[iid] = {
                "n": n,
                "cx": float(ix.mean()),
                "cy": float(iy.mean()),
                "z_min": float(iz.min()),
                "z_max": float(iz.max()),
                "hull_poly": build_hull_poly(
                    ix, iy, float(ix.mean()), float(iy.mean()), C.MERGE_HULL_BUFFER
                ),
            }

        na_by_size = sorted(na_stats.keys(), key=lambda i: na_stats[i]["n"], reverse=True)
        merged_round = 0
        consumed: set = set()

        for small_id in reversed(na_by_size):
            if small_id in consumed:
                continue
            ss = na_stats.get(small_id)
            if ss is None:
                continue

            centroid = Point(ss["cx"], ss["cy"])
            best_target, best_dist = None, float("inf")

            for large_id in na_by_size:
                if large_id == small_id or large_id in consumed:
                    continue
                ls = na_stats.get(large_id)
                if ls is None or ls["n"] <= ss["n"]:
                    continue
                if ss["n"] / ls["n"] >= C.MERGE_SIZE_RATIO:
                    continue
                dist = ((ss["cx"] - ls["cx"]) ** 2 + (ss["cy"] - ls["cy"]) ** 2) ** 0.5
                if dist > C.MERGE_NONANCHOR_DIST:
                    continue
                if ss["z_max"] < ls["z_min"] or ss["z_min"] > ls["z_max"]:
                    continue
                if not ls["hull_poly"].contains(centroid):
                    continue
                if dist < best_dist:
                    best_dist = dist
                    best_target = large_id

            if best_target is not None:
                inst_merged[inst_merged == small_id] = best_target
                consumed.add(small_id)
                na_stats[best_target]["n"] += ss["n"]
                merged_round += 1

        total_b += merged_round
        print(f"    Iteration {iteration}: {merged_round} merges")
        if merged_round == 0:
            break

    final_ids = np.unique(inst_merged)
    final_strong = strong & set(final_ids)
    print(
        f"  Total merges: {len(merge_map) + total_b} "
        f"(phase A: {len(merge_map)}, phase B: {total_b})"
    )
    print(
        f"  Final instances: {len(final_ids)} "
        f"(anchors: {len(final_strong)}, non-anchors: {len(final_ids) - len(final_strong)})"
    )
    print(f"  Step 5 time: {time.time() - t:.1f}s")

    return x, y, z, inst_merged, final_strong
