"""
Low-level I/O helpers for LAZ and PLY files.
"""

from __future__ import annotations

import os
from typing import Sequence

import laspy
import numpy as np


def ensure_dir(path: str) -> None:
    """Create *path* (and parents) if it does not exist."""
    os.makedirs(path, exist_ok=True)


def save_laz(
    path: str,
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    extra_dims: Sequence[tuple[str, type, np.ndarray]] | None = None,
) -> None:
    """Save a point cloud as compressed LAZ 1.4 (point format 6)."""
    header = laspy.LasHeader(point_format=6, version="1.4")
    header.offsets = [np.floor(x.min()), np.floor(y.min()), np.floor(z.min())]
    header.scales = [0.001, 0.001, 0.001]
    las = laspy.LasData(header)
    las.x, las.y, las.z = x, y, z
    if extra_dims:
        for name, dtype, values in extra_dims:
            las.add_extra_dim(laspy.ExtraBytesParams(name=name, type=dtype))
            setattr(las, name, values)
    las.write(path)


def write_ply_ascii(
    path: str,
    verts: np.ndarray,
    faces: np.ndarray | None,
    colors: np.ndarray,
) -> None:
    """Write an ASCII PLY mesh (or point cloud if *faces* is ``None``)."""
    with open(path, "w") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {len(verts)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        if faces is not None:
            f.write(f"element face {len(faces)}\n")
            f.write("property list uchar int vertex_indices\n")
        f.write("end_header\n")
        for vi in range(len(verts)):
            v, c = verts[vi], colors[vi]
            f.write(f"{v[0]:.3f} {v[1]:.3f} {v[2]:.3f} {c[0]} {c[1]} {c[2]}\n")
        if faces is not None:
            for face in faces:
                f.write(f"3 {face[0]} {face[1]} {face[2]}\n")


def write_ply_points(
    path: str,
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    *,
    colors: np.ndarray | None = None,
    extra_fields: list[tuple[str, str, np.ndarray]] | None = None,
    comments: list[str] | None = None,
) -> None:
    """Write a point-cloud PLY (no faces) with optional extra fields.

    Parameters
    ----------
    extra_fields : list of (name, ply_type, values)
        e.g. ``[("tree_id", "int", tid_arr), ("instance_id", "int", iid_arr)]``
    """
    n = len(x)
    with open(path, "w") as f:
        f.write("ply\nformat ascii 1.0\n")
        if comments:
            for c in comments:
                f.write(f"comment {c}\n")
        f.write(f"element vertex {n}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        if colors is not None:
            f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        if extra_fields:
            for name, ply_type, _ in extra_fields:
                f.write(f"property {ply_type} {name}\n")
        f.write("end_header\n")
        for i in range(n):
            parts = [f"{x[i]:.3f}", f"{y[i]:.3f}", f"{z[i]:.3f}"]
            if colors is not None:
                parts += [str(colors[i, 0]), str(colors[i, 1]), str(colors[i, 2])]
            if extra_fields:
                for _, _, vals in extra_fields:
                    parts.append(str(vals[i]))
            f.write(" ".join(parts) + "\n")
