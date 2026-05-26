"""
Step 3 — Strong anchor detection.
"""

from __future__ import annotations

import numpy as np

from sat_pp import config as C
from sat_pp.geometry import compute_instance_stats


def anchor_detection(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    inst: np.ndarray,
) -> tuple[dict, set]:
    """Identify strong anchors based on lowest-5-point Z, Z range, and count.

    Returns
    -------
    stats : dict
        Per-instance statistics (from :func:`compute_instance_stats`).
    strong : set
        Instance IDs classified as strong anchors.
    """
    print("\n" + "=" * 60)
    print("STEP 3: Strong anchor detection")
    print("=" * 60)

    unique_ids = np.unique(inst)
    stats = compute_instance_stats(x, y, z, inst, unique_ids)

    strong: set = set()
    for iid in unique_ids:
        s = stats[iid]
        if (
            s["z_low5"] < C.ANCHOR_Z_LOW5_MAX
            and s["z_range"] > C.ANCHOR_Z_RANGE_MIN
            and s["n"] >= C.ANCHOR_MIN_POINTS
        ):
            strong.add(iid)

    non_anchor = set(unique_ids) - strong
    print(f"  Strong anchors: {len(strong)}")
    print(f"  Non-anchors:    {len(non_anchor)}")
    return stats, strong
