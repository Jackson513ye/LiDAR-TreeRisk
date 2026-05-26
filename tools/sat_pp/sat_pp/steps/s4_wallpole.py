"""
Step 4 — Pole / wall filter (optional, default OFF).
"""

from __future__ import annotations

import numpy as np

from sat_pp import config as C
from sat_pp.geometry import compute_instance_stats


def wallpole_filter(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    inst: np.ndarray,
    stats: dict,
    strong: set,
):
    """Remove pole-like and wall-like instances using mid-slice XY narrowness.

    Returns
    -------
    x, y, z, inst : ndarray
        Filtered arrays.
    stats : dict
        Updated stats (with slice data).
    strong : set
        Anchors minus any removed.
    """
    print("\n" + "=" * 60)
    print("STEP 4: Pole / wall filter")
    print("=" * 60)

    unique_ids = np.unique(inst)

    # ensure slice stats are present
    if "median_mid_span" not in next(iter(stats.values())):
        stats = compute_instance_stats(
            x, y, z, inst, unique_ids, with_slices=True
        )

    poles: set = set()
    walls: set = set()

    for iid in unique_ids:
        s = stats[iid]
        if (
            s["z_range"] > C.POLE_Z_RANGE_MIN
            and s["crown_diam"] < C.POLE_CROWN_DIAM_MAX
            and s["median_mid_span"] < C.POLE_MID_SPAN_MAX
            and s["n"] < C.POLE_MAX_POINTS
        ):
            poles.add(iid)
            continue
        if (
            s["z_range"] > C.WALL_Z_RANGE_MIN
            and s["min_xy"] < C.WALL_MIN_XY_MAX
            and s["median_mid_min_span"] < C.WALL_MID_MIN_SPAN_MAX
            and s["aspect"] < C.WALL_ASPECT_MAX
        ):
            walls.add(iid)

    removed = poles | walls
    print(f"  Poles: {len(poles)}")
    print(f"  Walls: {len(walls)}")
    print(f"  Total removed: {len(removed)}")
    print(f"  Affecting strong anchors: {len(removed & strong)}")

    if removed:
        keep = ~np.isin(inst, list(removed))
        x, y, z, inst = x[keep], y[keep], z[keep], inst[keep]
        strong -= removed

    remaining = set(np.unique(inst))
    print(f"  Remaining: {len(remaining)} instances, {len(x):,} points")
    return x, y, z, inst, stats, strong
