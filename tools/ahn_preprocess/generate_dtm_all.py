"""
generate_dtm_all.py
===================
Reads each ROI's AHN DTM 0.5m GeoTIFF (EPSG:28992), clips to the ROI polygon,
triangulates the ground surface via a regular grid and exports:

  satpp_output/<roi>/openfoam/constant/triSurface/ground_roi{N}.stl
  satpp_output/<roi>/ground_roi{N}.ply   (for inspection)
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import rasterio
from rasterio.mask import mask as rio_mask
from rasterio.fill import fillnodata
from shapely.geometry import shape, mapping
import trimesh

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

ROOT = Path("/Volumes/Elements/thesis_data")
DTM_DIR = ROOT / "ahn5" / "dtm"
GEOJSON_DIR = ROOT / "ahn5" / "sat_input"
SATPP = ROOT / "satpp_output"
ROIS = ["roi1", "roi2", "roi3"]


def load_roi_polygon(roi: str):
    gj = GEOJSON_DIR / f"{roi}_rd.geojson"
    with open(gj) as f:
        fc = json.load(f)
    return shape(fc["features"][0]["geometry"])


def dtm_to_mesh(arr: np.ndarray, transform, nodata: float) -> trimesh.Trimesh:
    """
    Convert a 2-D DTM array to a triangle mesh.

    Each pixel centre is a vertex; each 2×2 block of pixels
    is split into 2 triangles (lower-left + upper-right).
    NoData cells are skipped entirely.
    """
    rows, cols = arr.shape
    # pixel centre coordinates
    col_idx, row_idx = np.meshgrid(np.arange(cols), np.arange(rows))
    xs, ys = rasterio.transform.xy(transform, row_idx, col_idx)
    xs = np.array(xs)
    ys = np.array(ys)
    zs = arr.astype(np.float64)

    # vertex array (row-major order)
    verts = np.stack([xs.ravel(), ys.ravel(), zs.ravel()], axis=1)

    # build face indices for every 2×2 block
    # top-left=TL, top-right=TR, bottom-left=BL, bottom-right=BR
    r = np.arange(rows - 1)
    c = np.arange(cols - 1)
    rr, cc = np.meshgrid(r, c, indexing="ij")
    TL = (rr * cols + cc).ravel()
    TR = (rr * cols + cc + 1).ravel()
    BL = ((rr + 1) * cols + cc).ravel()
    BR = ((rr + 1) * cols + cc + 1).ravel()

    # mask out quads that contain nodata
    nd = nodata if nodata is not None else np.finfo(np.float32).max
    valid_tl = zs.ravel()[TL] < nd * 0.9
    valid_tr = zs.ravel()[TR] < nd * 0.9
    valid_bl = zs.ravel()[BL] < nd * 0.9
    valid_br = zs.ravel()[BR] < nd * 0.9

    # triangle 1: TL-BL-BR, triangle 2: TL-BR-TR
    quad_ok = valid_tl & valid_bl & valid_br
    f1 = np.stack([TL[quad_ok], BL[quad_ok], BR[quad_ok]], axis=1)
    quad_ok2 = valid_tl & valid_br & valid_tr
    f2 = np.stack([TL[quad_ok2], BR[quad_ok2], TR[quad_ok2]], axis=1)

    faces = np.concatenate([f1, f2], axis=0)

    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    mesh = trimesh.Trimesh(
        vertices=mesh.vertices[np.unique(faces)],
        faces=mesh.faces,  # will be re-indexed below
        process=False,
    )
    # proper re-indexing
    used = np.unique(faces)
    old2new = np.full(len(verts), -1, dtype=np.int64)
    old2new[used] = np.arange(len(used))
    return trimesh.Trimesh(
        vertices=verts[used],
        faces=old2new[faces],
        process=False,
    )


def process_roi(roi: str) -> None:
    log.info(f"{'='*60}")
    log.info(f"  {roi.upper()}")
    log.info(f"{'='*60}")

    tif_path = DTM_DIR / f"dtm_{roi}.tif"
    poly = load_roi_polygon(roi)
    log.info(f"ROI polygon bounds: {tuple(round(x) for x in poly.bounds)}")

    # output paths
    of_trisurf = SATPP / roi / "openfoam" / "constant" / "triSurface"
    of_trisurf.mkdir(parents=True, exist_ok=True)
    out_stl = of_trisurf / f"ground_{roi}.stl"
    out_ply = SATPP / roi / f"ground_{roi}.ply"

    with rasterio.open(str(tif_path)) as ds:
        log.info(f"TIF: {ds.width}x{ds.height}px  nodata={ds.nodata}")

        # clip raster to ROI polygon
        clipped, transform = rio_mask(
            ds, [mapping(poly)], crop=True, nodata=ds.nodata
        )
        arr = clipped[0]
        nodata = ds.nodata

    log.info(f"Clipped: {arr.shape}  nodata cells: {np.sum(arr >= nodata * 0.9 if nodata else 0)}")

    # fill small nodata holes (water pixels, shadows)
    if nodata is not None:
        nd_mask = (arr >= nodata * 0.9).astype(np.uint8)
        if nd_mask.any():
            arr_filled = fillnodata(arr, mask=(~nd_mask.astype(bool)).astype(np.uint8), max_search_distance=20)
            arr = arr_filled

    mesh = dtm_to_mesh(arr, transform, nodata)
    log.info(f"Mesh: {len(mesh.vertices)} verts, {len(mesh.faces)} faces")

    mesh.export(str(out_ply))
    mesh.export(str(out_stl), file_type="stl_ascii")
    log.info(f"PLY → {out_ply}")
    log.info(f"STL → {out_stl}")


def main() -> None:
    for roi in ROIS:
        try:
            process_roi(roi)
        except Exception as e:
            log.error(f"{roi}: {e}", exc_info=True)
    log.info("Done.")


if __name__ == "__main__":
    main()
