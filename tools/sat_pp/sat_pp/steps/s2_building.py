"""
Step 2 — Filter instances whose centroid falls inside a 3DBAG building footprint.
"""

from __future__ import annotations

import glob
import os
import time

import numpy as np
from shapely.geometry import Point, MultiPoint
from shapely.strtree import STRtree

from sat_pp import config as C


def building_filter(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    inst: np.ndarray,
    bag_dir: str,
):
    """Remove instances whose centroid lies within a buffered 3DBAG footprint.

    Returns
    -------
    x, y, z, inst : ndarray
        Filtered arrays (same structure, fewer rows).
    """
    print("\n" + "=" * 60)
    print("STEP 2: 3DBAG building filter")
    print("=" * 60)
    t = time.time()

    obj_files = glob.glob(os.path.join(bag_dir, "*/*-LoD12-3D.obj"))
    print(f"  Found {len(obj_files)} OBJ tiles")

    all_footprints = []
    for obj_path in obj_files:
        print(f"    Parsing {os.path.basename(obj_path)}...")
        vertices: list[tuple[float, float, float]] = []
        buildings: dict[str, list] = {}
        current_building = None
        with open(obj_path, "r") as f:
            for line in f:
                line = line.strip()
                if line.startswith("v "):
                    parts = line.split()
                    vertices.append(
                        (float(parts[1]), float(parts[2]), float(parts[3]))
                    )
                elif line.startswith("o "):
                    current_building = line[2:]
                    buildings[current_building] = []
                elif line.startswith("f ") and current_building:
                    parts = line.split()[1:]
                    face_verts = [int(p.split("/")[0]) for p in parts]
                    buildings[current_building].append(face_verts)

        verts_arr = np.array(vertices)
        for _bname, faces in buildings.items():
            all_vidx: set[int] = set()
            for face in faces:
                for vi in face:
                    all_vidx.add(vi - 1)
            if len(all_vidx) < 3:
                continue
            bverts = verts_arr[list(all_vidx)]
            z_min = bverts[:, 2].min()
            ground_pts = bverts[bverts[:, 2] < z_min + 0.5, :2]
            if len(ground_pts) < 3:
                continue
            try:
                hull = MultiPoint(ground_pts.tolist()).convex_hull
                if hull.geom_type == "Polygon" and hull.area > 1.0:
                    all_footprints.append(hull)
            except Exception:
                continue

    print(f"  Building footprints: {len(all_footprints)}")

    buffered = [fp.buffer(C.BUILDING_BUFFER) for fp in all_footprints]
    building_tree = STRtree(buffered)

    unique_ids = np.unique(inst)
    inside: set = set()
    for iid in unique_ids:
        mask = inst == iid
        pt = Point(x[mask].mean(), y[mask].mean())
        for idx in building_tree.query(pt):
            if buffered[idx].contains(pt):
                inside.add(iid)
                break

    outside = set(unique_ids) - inside
    keep = np.isin(inst, list(outside))
    x, y, z, inst = x[keep], y[keep], z[keep], inst[keep]

    print(f"  Removed (inside buildings): {len(inside)} instances")
    print(f"  Remaining: {len(outside)} instances, {len(x):,} points")
    print(f"  Step 2 time: {time.time() - t:.1f}s")
    return x, y, z, inst
