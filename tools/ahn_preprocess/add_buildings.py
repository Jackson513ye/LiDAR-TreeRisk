"""
add_buildings.py
================
For each ROI:
  1. Load all LoD2.2 OBJ tiles from 3dbag/<roi>/
  2. Merge into a single mesh
  3. Clip: keep only faces whose XY centroid falls inside the ROI polygon
     (roi polygon from ahn5/sat_input/roi{N}_rd.geojson, EPSG:28992)
  4. Export:
       satpp_output/<roi>/crowns/../buildings_roi{N}.ply     (binary, for inspection)
       satpp_output/<roi>/openfoam/constant/triSurface/buildings_roi{N}.stl

fvOptions and snappyHexMeshDict are NOT touched.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import trimesh
from shapely.geometry import Polygon, shape

ROOT = Path("/Volumes/Elements/thesis_data")
BAG_DIR = ROOT / "3dbag"
SATPP = ROOT / "satpp_output"
GEOJSON_DIR = ROOT / "ahn5" / "sat_input"
ROIS = ["roi1", "roi2", "roi3"]


def load_roi_polygon(roi: str) -> Polygon:
    gj = GEOJSON_DIR / f"{roi}_rd.geojson"
    with open(gj) as f:
        fc = json.load(f)
    geom = fc["features"][0]["geometry"]
    return shape(geom)


def load_and_merge_objs(roi: str) -> trimesh.Trimesh:
    """Load all LoD2.2 OBJ tiles for a ROI and concatenate."""
    obj_files = sorted(
        p
        for p in (BAG_DIR / roi).rglob("*LoD22*.obj")
        if not p.name.startswith("._")
    )
    if not obj_files:
        raise FileNotFoundError(f"No LoD2.2 OBJ files found under {BAG_DIR / roi}")

    meshes = []
    for obj_path in obj_files:
        loaded = trimesh.load(str(obj_path), force="mesh", skip_texture=True)
        # trimesh.load may return a Scene for OBJ — flatten it
        if isinstance(loaded, trimesh.Scene):
            parts = [g for g in loaded.geometry.values() if len(g.faces) > 0]
            if parts:
                meshes.append(trimesh.util.concatenate(parts))
        elif isinstance(loaded, trimesh.Trimesh) and len(loaded.faces) > 0:
            meshes.append(loaded)
        print(f"    loaded {obj_path.name}: {sum(len(m.faces) for m in meshes[-1:])} faces")

    if not meshes:
        raise ValueError(f"All OBJ files empty for {roi}")
    return trimesh.util.concatenate(meshes)


def clip_to_roi(mesh: trimesh.Trimesh, poly: Polygon) -> trimesh.Trimesh:
    """
    Keep faces whose XY centroid is inside the ROI polygon.
    Uses shapely vectorised contains via prepared geometry.
    """
    from shapely import prepare
    from shapely.geometry import MultiPoint

    prepare(poly)

    # face centroids in XY
    centroids = mesh.triangles_center[:, :2]  # (N, 2)

    # batch contains check (shapely 2.x API)
    from shapely import contains_xy
    mask = contains_xy(poly, centroids[:, 0], centroids[:, 1])

    kept_faces = mesh.faces[mask]
    if len(kept_faces) == 0:
        raise ValueError("No faces inside ROI polygon — check coordinate systems")

    # rebuild mesh keeping only referenced vertices
    used_idx = np.unique(kept_faces)
    old_to_new = np.full(len(mesh.vertices), -1, dtype=np.int64)
    old_to_new[used_idx] = np.arange(len(used_idx))
    new_verts = mesh.vertices[used_idx]
    new_faces = old_to_new[kept_faces]
    return trimesh.Trimesh(vertices=new_verts, faces=new_faces, process=False)


def process_roi(roi: str) -> None:
    print(f"\n{'='*60}\n  {roi.upper()}\n{'='*60}")

    # output paths
    of_trisurf = SATPP / roi / "openfoam" / "constant" / "triSurface"
    of_trisurf.mkdir(parents=True, exist_ok=True)
    out_stl = of_trisurf / f"buildings_{roi}.stl"
    out_ply = SATPP / roi / f"buildings_{roi}.ply"

    # 1. ROI polygon
    poly = load_roi_polygon(roi)
    print(f"  ROI polygon: {poly.bounds}")

    # 2. Merge OBJ tiles
    print("  Loading OBJ tiles...")
    merged = load_and_merge_objs(roi)
    print(f"  Merged: {len(merged.vertices)} verts, {len(merged.faces)} faces")

    # 3. Clip
    print("  Clipping to ROI polygon...")
    clipped = clip_to_roi(merged, poly)
    print(f"  Clipped: {len(clipped.vertices)} verts, {len(clipped.faces)} faces")

    # 4. Export
    clipped.export(str(out_ply))
    clipped.export(str(out_stl), file_type="stl_ascii")
    print(f"  PLY → {out_ply}")
    print(f"  STL → {out_stl}")


def main() -> None:
    for roi in ROIS:
        try:
            process_roi(roi)
        except Exception as e:
            print(f"  [ERROR] {roi}: {e}")
    print("\nDone.")


if __name__ == "__main__":
    main()
