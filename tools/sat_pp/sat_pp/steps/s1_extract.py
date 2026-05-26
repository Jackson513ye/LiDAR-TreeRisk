"""
Step 1 — Extract tree points from SaT output & tile-overlap deduplication.
"""

from __future__ import annotations

import time

import numpy as np
from scipy.spatial import cKDTree

from sat_pp import config as C


def extract_and_dedup(sat_laz_path: str):
    """Load the SaT LAZ, keep tree points, merge tile-overlap instances and
    remove duplicate coordinates.

    Returns
    -------
    x, y, z : ndarray
        Deduplicated tree point coordinates.
    inst : ndarray (int)
        Instance label per point (after overlap merge).
    """
    import laspy

    print("=" * 60)
    print("STEP 1: Extract tree points & deduplicate")
    print("=" * 60)
    t = time.time()

    las = laspy.read(sat_laz_path)
    x = np.array(las.x)
    y = np.array(las.y)
    z = np.array(las.z)
    pred_inst = np.array(las["PredInstance"])
    pred_sem = np.array(las["PredSemantic"])
    print(f"  Loaded {len(x):,} points from {sat_laz_path}")

    # ---- keep tree points only ----
    tree_mask = (pred_sem == 1) & (pred_inst > 0)
    tx, ty, tz = x[tree_mask], y[tree_mask], z[tree_mask]
    t_inst = pred_inst[tree_mask]
    print(f"  Tree points: {tree_mask.sum():,}")

    unique_inst = np.unique(t_inst)
    print(f"  Unique instances: {len(unique_inst)}")

    # ---- instance bounding boxes ----
    inst_info: dict = {}
    for iid in unique_inst:
        mask = t_inst == iid
        inst_info[iid] = {
            "size": int(mask.sum()),
            "xmin": tx[mask].min(),
            "xmax": tx[mask].max(),
            "ymin": ty[mask].min(),
            "ymax": ty[mask].max(),
        }

    # ---- candidate overlap pairs ----
    inst_ids = list(inst_info.keys())
    cx = np.array([(inst_info[i]["xmin"] + inst_info[i]["xmax"]) / 2 for i in inst_ids])
    cy = np.array([(inst_info[i]["ymin"] + inst_info[i]["ymax"]) / 2 for i in inst_ids])
    centroid_tree = cKDTree(np.column_stack([cx, cy]))
    candidate_pairs = centroid_tree.query_pairs(r=C.CENTROID_SEARCH_RADIUS)

    filtered_pairs = []
    for i_idx, j_idx in candidate_pairs:
        iA, iB = inst_ids[i_idx], inst_ids[j_idx]
        a, b = inst_info[iA], inst_info[iB]
        if (
            a["xmin"] - C.BBOX_BUFFER <= b["xmax"]
            and a["xmax"] + C.BBOX_BUFFER >= b["xmin"]
            and a["ymin"] - C.BBOX_BUFFER <= b["ymax"]
            and a["ymax"] + C.BBOX_BUFFER >= b["ymin"]
        ):
            filtered_pairs.append((iA, iB))

    print(f"  Candidate merge pairs: {len(filtered_pairs)}")

    # ---- per-instance KD-trees ----
    inst_kdtrees: dict = {}
    inst_points: dict = {}
    for iid in unique_inst:
        mask = t_inst == iid
        pts = np.column_stack([tx[mask], ty[mask], tz[mask]])
        inst_points[iid] = pts
        inst_kdtrees[iid] = cKDTree(pts)

    # ---- Union-Find ----
    parent = {iid: iid for iid in unique_inst}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra == rb:
            return
        if inst_info[ra]["size"] < inst_info[rb]["size"]:
            parent[ra] = rb
        else:
            parent[rb] = ra

    merge_count = 0
    for iA, iB in filtered_pairs:
        if find(iA) == find(iB):
            continue
        if inst_info[iA]["size"] <= inst_info[iB]["size"]:
            small_id, large_id = iA, iB
        else:
            small_id, large_id = iB, iA

        dists, _ = inst_kdtrees[large_id].query(inst_points[small_id])
        overlap_ratio = (dists <= C.OVERLAP_DIST).sum() / len(dists)
        if overlap_ratio >= C.MERGE_OVERLAP_THRESHOLD:
            union(small_id, large_id)
            merge_count += 1

    print(f"  Instance merges (tile overlap): {merge_count}")

    # ---- remap instance IDs ----
    new_inst = np.array([find(i) for i in t_inst])
    new_unique = np.unique(new_inst)
    print(f"  Instances after merge: {len(new_unique)}")

    # ---- coordinate deduplication (mm precision) ----
    keep_mask = np.ones(len(tx), dtype=bool)
    dedup_count = 0
    for gid in new_unique:
        gmask = new_inst == gid
        if gmask.sum() < 2:
            continue
        gx, gy, gz = tx[gmask], ty[gmask], tz[gmask]
        gidx = np.where(gmask)[0]
        keys = (
            np.round(gx * 100).astype(np.int64) * 10**10
            + np.round(gy * 100).astype(np.int64) * 10**5
            + np.round(gz * 100).astype(np.int64)
        )
        _, first_idx = np.unique(keys, return_index=True)
        dup_mask = np.ones(len(gx), dtype=bool)
        dup_mask[first_idx] = False
        n_dup = dup_mask.sum()
        if n_dup > 0:
            dedup_count += n_dup
            keep_mask[gidx[dup_mask]] = False

    tx, ty, tz = tx[keep_mask], ty[keep_mask], tz[keep_mask]
    new_inst = new_inst[keep_mask]
    print(f"  Deduplicated: removed {dedup_count:,} points, {len(tx):,} remaining")
    print(f"  Step 1 time: {time.time() - t:.1f}s")

    return tx, ty, tz, new_inst
