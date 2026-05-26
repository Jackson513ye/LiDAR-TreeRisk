"""
Geometric helpers shared across pipeline steps.

* ``compute_instance_stats`` — per-instance bounding-box / Z statistics
* ``build_hull_poly`` — 2-D convex hull with buffer
* ``make_cylinder_mesh`` — cylinder mesh for PLY visualisation
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import ConvexHull
from shapely.geometry import Point, Polygon, MultiPoint


# ------------------------------------------------------------------
# Instance statistics
# ------------------------------------------------------------------

def compute_instance_stats(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    inst: np.ndarray,
    unique_ids: np.ndarray,
    *,
    with_slices: bool = False,
) -> dict:
    """Return a dict ``{instance_id: stats_dict}`` with geometric properties.

    When *with_slices* is ``True`` the function also computes the median XY
    span in the middle three height slices (used by the pole / wall filter).
    """
    stats: dict = {}
    for iid in unique_ids:
        mask = inst == iid
        ix, iy, iz = x[mask], y[mask], z[mask]
        n = int(mask.sum())
        if n == 0:
            continue

        z_low5 = float(np.mean(np.sort(iz)[:5])) if n >= 5 else float(iz.min())
        z_min, z_max = float(iz.min()), float(iz.max())
        z_range = z_max - z_min
        dx = float(ix.max() - ix.min())
        dy = float(iy.max() - iy.min())
        crown_diam = (dx + dy) / 2.0

        s: dict = {
            "n": n,
            "cx": float(ix.mean()),
            "cy": float(iy.mean()),
            "z_min": z_min,
            "z_max": z_max,
            "z_range": z_range,
            "z_low5": z_low5,
            "dx": dx,
            "dy": dy,
            "crown_diam": crown_diam,
            "min_xy": min(dx, dy),
            "aspect": crown_diam / z_range if z_range > 0 else 999.0,
        }

        if with_slices:
            slice_spans: list[float] = []
            slice_min_spans: list[float] = []
            if z_range > 1.0 and n >= 10:
                edges = np.linspace(z_min, z_max, 6)
                for si in range(5):
                    smask = (iz >= edges[si]) & (iz < edges[si + 1])
                    sn = smask.sum()
                    if sn > 1:
                        sdx = float(ix[smask].max() - ix[smask].min())
                        sdy = float(iy[smask].max() - iy[smask].min())
                        slice_spans.append((sdx + sdy) / 2.0)
                        slice_min_spans.append(min(sdx, sdy))
                    else:
                        slice_spans.append(0.0)
                        slice_min_spans.append(0.0)
            else:
                slice_spans = [crown_diam] * 5
                slice_min_spans = [min(dx, dy)] * 5

            mid_spans = slice_spans[1:4]
            s["median_mid_span"] = float(np.median(mid_spans))
            s["median_mid_min_span"] = float(np.median(slice_min_spans[1:4]))

        stats[iid] = s
    return stats


# ------------------------------------------------------------------
# Convex hull polygon
# ------------------------------------------------------------------

def build_hull_poly(
    ix: np.ndarray,
    iy: np.ndarray,
    cx: float,
    cy: float,
    buffer: float,
):
    """Build a 2-D convex hull polygon with *buffer*, or a buffered point."""
    n = len(ix)
    if n >= 4:
        try:
            pts2d = np.column_stack([ix, iy])
            hull = ConvexHull(pts2d)
            return Polygon(pts2d[hull.vertices]).buffer(buffer)
        except Exception:
            pass
    return Point(cx, cy).buffer(buffer)


# ------------------------------------------------------------------
# Cylinder mesh (for PLY visualisation)
# ------------------------------------------------------------------

def make_cylinder_mesh(
    cx: float,
    cy: float,
    r: float,
    z_lo: float,
    z_hi: float,
    n_seg: int,
    color: np.ndarray,
    vert_offset: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate cylinder mesh vertices, triangular faces, and per-vertex colors."""
    angles = np.linspace(0, 2 * np.pi, n_seg, endpoint=False)
    cos_a, sin_a = np.cos(angles), np.sin(angles)

    verts = np.zeros((2 * n_seg + 2, 3), dtype=np.float64)
    for si in range(n_seg):
        verts[si] = [cx + r * cos_a[si], cy + r * sin_a[si], z_lo]
        verts[n_seg + si] = [cx + r * cos_a[si], cy + r * sin_a[si], z_hi]
    verts[2 * n_seg] = [cx, cy, z_lo]
    verts[2 * n_seg + 1] = [cx, cy, z_hi]

    faces = []
    for si in range(n_seg):
        si_next = (si + 1) % n_seg
        faces.append([si, si_next, n_seg + si])
        faces.append([si_next, n_seg + si_next, n_seg + si])
        faces.append([2 * n_seg, si_next, si])
        faces.append([2 * n_seg + 1, n_seg + si, n_seg + si_next])

    faces_arr = np.array(faces, dtype=np.int32) + vert_offset
    colors_arr = np.tile(color, (len(verts), 1))
    return verts, faces_arr, colors_arr
