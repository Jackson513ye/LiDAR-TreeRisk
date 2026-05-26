"""
Compute structural tree parameters from individual-tree PLY point clouds.

Parameters computed:
  - Tree height        (top-5% method)
  - DBH                (RANSAC circle fit at breast height, adapted for sparse ALS)
  - Crown diameter     (convex-hull max distance)
  - Crown depth        (Z-gradient crown-base detection)

After computation, DBH is compared against the inventory
STAMDIAMETERKLASSE range to check consistency.

Usage:
    python3 compute_tree_params.py
"""

from __future__ import annotations

import csv
import json
import os
import re
import time
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull


# ═════════════════════════════════════════════════════════════════════
# Paths & settings
# ═════════════════════════════════════════════════════════════════════
ROOT = Path(__file__).resolve().parent.parent
INDIVIDUAL_TREES_DIR = ROOT / "output" / "individual_trees"
GEOJSON_PATH = ROOT / "input" / "bomen_denhaag_roi.geojson"

PLOT_DIAGNOSTICS = True
DIAG_DIR = ROOT / "output" / "tree_diagnostics"
OUTPUT_CSV = ROOT / "output" / "tree_parameters.csv"


# ═════════════════════════════════════════════════════════════════════
# PLY reader
# ═════════════════════════════════════════════════════════════════════
def read_ply(path: Path) -> tuple[np.ndarray, dict[str, str]]:
    """Read an ASCII PLY file.

    Returns (points_xyz, comments_dict).
    ``points_xyz`` has shape (N, 3).
    """
    comments: dict[str, str] = {}
    n_vertices = 0
    header_end = 0

    with open(path) as f:
        for line in f:
            header_end += 1
            stripped = line.strip()
            if stripped.startswith("comment"):
                parts = stripped.split(None, 2)
                if len(parts) >= 3:
                    comments[parts[1]] = parts[2]
            elif stripped.startswith("element vertex"):
                n_vertices = int(stripped.split()[-1])
            elif stripped == "end_header":
                break

        points = np.empty((n_vertices, 3), dtype=np.float64)
        for i, line in enumerate(f):
            if i >= n_vertices:
                break
            parts = line.split()
            points[i] = float(parts[0]), float(parts[1]), float(parts[2])

    return points, comments


# ═════════════════════════════════════════════════════════════════════
# 1. Tree height  (top-5 % method)
# ═════════════════════════════════════════════════════════════════════
def compute_height(z: np.ndarray) -> dict:
    n = len(z)
    top_k = max(1, int(np.ceil(n * 0.05)))
    bot_k = min(5, n)
    z_sorted = np.sort(z)
    z_top = z_sorted[-top_k:].mean()
    z_base = z_sorted[:bot_k].mean()
    return {
        "height_m": round(z_top - z_base, 2),
        "z_top": round(z_top, 2),
        "z_base": round(z_base, 2),
    }


# ═════════════════════════════════════════════════════════════════════
# 2. DBH — RANSAC circle fit (adapted for sparse ALS)
# ═════════════════════════════════════════════════════════════════════
def _circle_from_3pts(p1, p2, p3):
    """Circumscribed circle through 3 2-D points."""
    ax, ay = p1
    bx, by = p2
    cx, cy = p3
    d = 2.0 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    if abs(d) < 1e-12:
        return None
    ux = ((ax**2 + ay**2) * (by - cy)
          + (bx**2 + by**2) * (cy - ay)
          + (cx**2 + cy**2) * (ay - by)) / d
    uy = ((ax**2 + ay**2) * (cx - bx)
          + (bx**2 + by**2) * (ax - cx)
          + (cx**2 + cy**2) * (bx - ax)) / d
    r = np.hypot(ax - ux, ay - uy)
    return ux, uy, r


def _ransac_circle(pts2d, n_iter=3000, inlier_thresh=0.03):
    """RANSAC circle fit.  Returns (cx, cy, r, n_inliers) or Nones."""
    n = len(pts2d)
    if n < 3:
        return None, None, None, 0
    best_inliers = 0
    best = None
    for _ in range(n_iter):
        idx = np.random.choice(n, 3, replace=False)
        res = _circle_from_3pts(pts2d[idx[0]], pts2d[idx[1]], pts2d[idx[2]])
        if res is None:
            continue
        cx, cy, r = res
        if r > 0.75 or r < 0.01:          # reject unreasonable radii
            continue
        dists = np.abs(np.hypot(pts2d[:, 0] - cx, pts2d[:, 1] - cy) - r)
        inliers = int((dists < inlier_thresh).sum())
        if inliers > best_inliers:
            best_inliers = inliers
            best = (cx, cy, r)
    if best is None:
        return None, None, None, 0
    return *best, best_inliers


def _remove_outliers_center(pts2d, std_ratio=2.0):
    center = pts2d.mean(axis=0)
    dists = np.hypot(pts2d[:, 0] - center[0], pts2d[:, 1] - center[1])
    med = np.median(dists)
    mad = np.median(np.abs(dists - med))
    thresh = med + std_ratio * 1.4826 * mad
    return pts2d[dists < thresh]


def compute_dbh(
    xyz: np.ndarray,
    breast_height: float = 1.3,
    tolerance: float = 0.5,       # wider for sparse ALS
    n_runs: int = 20,
    min_points: int = 3,          # lower threshold for ALS
) -> dict:
    """Compute DBH via RANSAC circle fitting at breast height.

    For sparse ALS (8-10 pts/m²), ``tolerance`` is set wide (±0.5 m) and
    ``min_points`` is lowered to 3.
    """
    z = xyz[:, 2]
    z_min = z.min()
    rel_z = z - z_min
    mask = (rel_z >= breast_height - tolerance) & (rel_z <= breast_height + tolerance)
    bh_pts = xyz[mask]

    if len(bh_pts) < min_points:
        return {"dbh_cm": None, "dbh_error": f"breast-height points: {len(bh_pts)}"}

    pts2d = bh_pts[:, :2].copy()

    # outlier removal (only if enough points)
    if len(pts2d) > 6:
        pts2d = _remove_outliers_center(pts2d)
    if len(pts2d) < min_points:
        return {"dbh_cm": None, "dbh_error": f"after outlier removal: {len(pts2d)}"}

    radii = []
    for _ in range(n_runs):
        _, _, r, inliers = _ransac_circle(pts2d)
        if r is not None and inliers >= min_points:
            radii.append(r)

    if not radii:
        return {"dbh_cm": None, "dbh_error": "RANSAC failed"}

    avg_r = float(np.mean(radii))
    std_r = float(np.std(radii))
    return {
        "dbh_cm": round(avg_r * 200, 1),      # diameter in cm
        "dbh_std_cm": round(std_r * 200, 1),
        "dbh_n_breast_pts": len(pts2d),
        "dbh_n_runs": len(radii),
    }


# ═════════════════════════════════════════════════════════════════════
# 3. Crown diameter  (robust convex-hull max distance)
# ═════════════════════════════════════════════════════════════════════
def _remove_xy_outliers(xy: np.ndarray, percentile: float = 95.0) -> np.ndarray:
    """Remove XY outliers based on distance from median center.

    Points whose distance from the median (x, y) exceeds the given
    percentile threshold are discarded.  This makes the subsequent
    convex-hull diameter robust against isolated noisy returns.
    """
    if len(xy) < 6:
        return xy
    centre = np.median(xy, axis=0)
    dists = np.hypot(xy[:, 0] - centre[0], xy[:, 1] - centre[1])
    cutoff = np.percentile(dists, percentile)
    mask = dists <= cutoff
    # Keep at least 3 points so the hull can still be built
    if mask.sum() < 3:
        return xy
    return xy[mask]


def compute_crown_diameter(xy: np.ndarray,
                           outlier_percentile: float = 95.0) -> dict:
    """Crown diameter = max pairwise distance on XY convex hull.

    Before computing the hull, points farther than the
    ``outlier_percentile``-th percentile distance from the median
    centre are removed, making the result robust against noisy returns.

    Returns dict with 'crown_diam_m' and diagnostic keys
    '_xy_clean', '_hull_vertices' (for plotting).
    """
    result: dict = {"_xy_clean": xy, "_hull_vertices": None}

    if len(xy) < 3:
        x_range = xy[:, 0].ptp()
        y_range = xy[:, 1].ptp()
        result["crown_diam_m"] = round((x_range + y_range) / 2, 2)
        return result

    # --- outlier removal ---
    xy_clean = _remove_xy_outliers(xy, percentile=outlier_percentile)
    result["_xy_clean"] = xy_clean

    try:
        hull = ConvexHull(xy_clean)
        hp = xy_clean[hull.vertices]
        result["_hull_vertices"] = hp
        n = len(hp)
        max_d = 0.0
        for i in range(n):
            for j in range(i + 1, n):
                d = np.hypot(hp[i, 0] - hp[j, 0], hp[i, 1] - hp[j, 1])
                if d > max_d:
                    max_d = d
        result["crown_diam_m"] = round(max_d, 2)
        return result
    except Exception:
        x_range = xy_clean[:, 0].ptp()
        y_range = xy_clean[:, 1].ptp()
        result["crown_diam_m"] = round((x_range + y_range) / 2, 2)
        return result


# ═════════════════════════════════════════════════════════════════════
# 4. Crown depth  (Z-gradient method)
# ═════════════════════════════════════════════════════════════════════
def compute_crown_depth(z: np.ndarray, bin_size: float = 0.25) -> dict:
    """Find crown base via maximum gradient in Z point-count histogram.

    ``bin_size`` is set to 0.25 m (wider than the original 0.1 m) to
    cope with sparse ALS data.
    """
    z_min, z_max = z.min(), z.max()
    tree_h = z_max - z_min
    if tree_h < 1.0:
        return {"crown_depth_m": round(tree_h, 2), "crown_base_m": 0.0}

    rel_z = z - z_min
    n_bins = max(4, int(np.ceil(tree_h / bin_size)))
    counts, edges = np.histogram(rel_z, bins=n_bins)
    heights = (edges[:-1] + edges[1:]) / 2.0

    # smooth
    if len(counts) >= 3:
        kernel = np.ones(3) / 3.0
        counts_s = np.convolve(counts.astype(float), kernel, mode="same")
    else:
        counts_s = counts.astype(float)

    grad = np.gradient(counts_s)

    # search in 20%-80% of tree height
    lo, hi = tree_h * 0.2, tree_h * 0.8
    mask = (heights >= lo) & (heights <= hi)
    if mask.any():
        valid_idx = np.where(mask)[0]
        best = valid_idx[np.argmax(grad[mask])]
    else:
        best = int(np.argmax(grad))

    crown_base = float(heights[best])
    crown_depth = tree_h - crown_base

    return {
        "crown_depth_m": round(crown_depth, 2),
        "crown_base_rel_m": round(crown_base, 2),
        # diagnostic keys for plotting
        "_grad_heights": heights,
        "_grad_values": grad,
        "_counts_smooth": counts_s,
        "_crown_base": crown_base,
        "_tree_h": tree_h,
    }


# ═════════════════════════════════════════════════════════════════════
# Diagnostic plotting
# ═════════════════════════════════════════════════════════════════════
def plot_crown_diagnostics(
    tid: int,
    pts: np.ndarray,
    cd: dict,
    cdepth: dict,
    out_dir: Path,
) -> None:
    """Save a 2-panel diagnostic figure for one tree.

    Left  – top-down XY view: point cloud, convex hull, crown-diameter circle.
    Right – gradient profile + side-view of points coloured by crown base.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Polygon

    xy_all = pts[:, :2]
    z_all = pts[:, 2]
    z_min = z_all.min()
    rel_z = z_all - z_min

    xy_clean = cd.get("_xy_clean", xy_all)
    hull_verts = cd.get("_hull_vertices")
    crown_diam = cd["crown_diam_m"]

    grad_heights = cdepth.get("_grad_heights")
    grad_values = cdepth.get("_grad_values")
    crown_base_rel = cdepth.get("_crown_base", 0.0)
    tree_h = cdepth.get("_tree_h", float(np.ptp(rel_z)))

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # ── Panel 1: top-down XY ────────────────────────────────────────
    ax1 = axes[0]
    # all raw points (light grey)
    ax1.scatter(xy_all[:, 0], xy_all[:, 1], s=1, c="0.75", alpha=0.4,
                label="raw pts")
    # cleaned points
    ax1.scatter(xy_clean[:, 0], xy_clean[:, 1], s=1, c="steelblue",
                alpha=0.6, label="cleaned pts")

    centre = np.median(xy_clean, axis=0)

    # convex hull polygon
    if hull_verts is not None and len(hull_verts) >= 3:
        poly = Polygon(hull_verts, closed=True, fill=False,
                       edgecolor="darkorange", linewidth=1.2,
                       label="convex hull")
        ax1.add_patch(poly)

    # crown-diameter circle
    circ = Circle(centre, crown_diam / 2.0, fill=False,
                  edgecolor="red", linewidth=1.5, linestyle="--",
                  label=f"crown Ø = {crown_diam:.2f} m")
    ax1.add_patch(circ)
    ax1.plot(*centre, "r+", markersize=10)

    ax1.set_aspect("equal")
    ax1.set_title(f"Tree {tid} — Crown diameter (top-down)")
    ax1.set_xlabel("X (m)")
    ax1.set_ylabel("Y (m)")
    ax1.legend(fontsize=7, loc="upper right")

    # ── Panel 2: gradient curve + side view ─────────────────────────
    ax2a = axes[1]
    ax2b = ax2a.twiny()  # side-view scatter shares Y axis

    # side-view scatter: X vs relative-Z, coloured by above/below crown base
    above = rel_z >= crown_base_rel
    ax2b.scatter(xy_all[~above, 0], rel_z[~above], s=1, c="0.70",
                 alpha=0.3, label="trunk pts")
    ax2b.scatter(xy_all[above, 0], rel_z[above], s=1, c="forestgreen",
                 alpha=0.3, label="crown pts")
    ax2b.set_xlabel("X (m)", fontsize=8, color="grey")
    ax2b.tick_params(axis="x", labelsize=7, colors="grey")

    # gradient curve
    if grad_heights is not None and grad_values is not None:
        ax2a.plot(grad_values, grad_heights, color="navy", linewidth=1.5,
                  label="density gradient")
        ax2a.set_xlabel("Gradient (dN/dh)", fontsize=9)

    # crown base line
    ax2a.axhline(crown_base_rel, color="red", linewidth=1.2, linestyle="--",
                 label=f"crown base = {crown_base_rel:.2f} m")
    ax2a.axhline(tree_h, color="black", linewidth=0.8, linestyle=":",
                 label=f"tree top = {tree_h:.2f} m")

    ax2a.set_ylabel("Relative height (m)")
    ax2a.set_title(f"Tree {tid} — Crown depth (side view + gradient)")
    ax2a.legend(fontsize=7, loc="upper left")

    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"tree_{tid}.png", dpi=120)
    plt.close(fig)


# ═════════════════════════════════════════════════════════════════════
# 5. Inventory comparison
# ═════════════════════════════════════════════════════════════════════
_RANGE_RE = re.compile(r"(\d+)\s*-\s*(\d+)")


def _parse_range(s: str) -> tuple[float, float] | None:
    m = _RANGE_RE.search(s)
    if m:
        return float(m.group(1)), float(m.group(2))
    return None


def load_inventory(geojson_path: str | Path) -> dict[int, dict]:
    with open(geojson_path) as f:
        gj = json.load(f)
    inv: dict[int, dict] = {}
    for feat in gj["features"]:
        p = feat["properties"]
        tid = int(p["ID"])
        inv[tid] = {
            "species": p.get("BOOMSOORT_WETENSCHAPPELIJ") or "",
            "leeftijd": p.get("LEEFTIJD"),
            "stamdiameter_klasse": p.get("STAMDIAMETERKLASSE") or "",
        }
    return inv


# ═════════════════════════════════════════════════════════════════════
# Main
# ═════════════════════════════════════════════════════════════════════
CSV_FIELDS = [
    "tree_id", "species", "leeftijd",
    "height_m", "z_top", "z_base",
    "dbh_cm", "dbh_std_cm", "dbh_n_breast_pts", "dbh_n_runs",
    "stamdiameter_klasse", "dbh_in_range",
    "crown_diam_m",
    "crown_depth_m", "crown_base_rel_m",
    "n_points",
]


def main():
    t0 = time.time()
    print("=" * 65)
    print("TREE PARAMETER COMPUTATION  (ALS point clouds)")
    print("=" * 65)

    # ── inventory ────────────────────────────────────────────────────
    inv = load_inventory(GEOJSON_PATH)
    print(f"  Inventory: {len(inv)} trees")

    # ── collect PLY files ────────────────────────────────────────────
    ply_files = sorted(
        p for p in INDIVIDUAL_TREES_DIR.glob("*.ply")
        if not p.name.startswith("._")
    )
    print(f"  PLY files: {len(ply_files)}")
    print()

    rows: list[dict] = []
    dbh_ok = 0
    dbh_fail = 0
    dbh_in_range = 0
    dbh_out_range = 0
    dbh_no_range = 0

    for i, ply_path in enumerate(ply_files):
        pts, comments = read_ply(ply_path)
        tid = int(comments.get("tree_id", 0))
        n_pts = len(pts)

        # parameters
        h = compute_height(pts[:, 2])
        dbh = compute_dbh(pts)
        cd = compute_crown_diameter(pts[:, :2])
        cdepth = compute_crown_depth(pts[:, 2])

        # diagnostic plot
        if PLOT_DIAGNOSTICS:
            plot_crown_diagnostics(tid, pts, cd, cdepth, DIAG_DIR)

        # inventory match
        inv_data = inv.get(tid, {})
        klasse = inv_data.get("stamdiameter_klasse", "")
        in_range = ""
        if dbh.get("dbh_cm") is not None and klasse:
            rng = _parse_range(klasse)
            if rng:
                lo, hi = rng
                in_range = "yes" if lo <= dbh["dbh_cm"] <= hi else "no"
                if in_range == "yes":
                    dbh_in_range += 1
                else:
                    dbh_out_range += 1
            else:
                dbh_no_range += 1

        if dbh.get("dbh_cm") is not None:
            dbh_ok += 1
        else:
            dbh_fail += 1

        row = {
            "tree_id": tid,
            "species": inv_data.get("species", comments.get("species", "")),
            "leeftijd": inv_data.get("leeftijd", comments.get("leeftijd", "")),
            "n_points": n_pts,
            "stamdiameter_klasse": klasse,
            "dbh_in_range": in_range,
        }
        row.update(h)
        row.update(dbh)
        row.update(cd)
        row.update(cdepth)
        rows.append(row)

        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(ply_files)} trees processed …")

    # ── write CSV ────────────────────────────────────────────────────
    os.makedirs(OUTPUT_CSV.parent, exist_ok=True)
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    # ── summary ──────────────────────────────────────────────────────
    heights = [r["height_m"] for r in rows if r.get("height_m")]
    dbhs = [r["dbh_cm"] for r in rows if r.get("dbh_cm")]
    crowns = [r["crown_diam_m"] for r in rows if r.get("crown_diam_m")]
    cdepths = [r["crown_depth_m"] for r in rows if r.get("crown_depth_m")]

    print(f"\n{'=' * 65}")
    print(f"RESULTS  →  {OUTPUT_CSV}")
    print(f"{'=' * 65}")
    print(f"  Trees processed:   {len(rows)}")
    if heights:
        h = np.array(heights)
        print(f"  Height:    min={h.min():.1f}  mean={h.mean():.1f}  max={h.max():.1f} m")
    if dbhs:
        d = np.array(dbhs)
        print(f"  DBH:       min={d.min():.1f}  mean={d.mean():.1f}  max={d.max():.1f} cm")
    if crowns:
        c = np.array(crowns)
        print(f"  Crown Ø:   min={c.min():.1f}  mean={c.mean():.1f}  max={c.max():.1f} m")
    if cdepths:
        cd = np.array(cdepths)
        print(f"  Crown dep: min={cd.min():.1f}  mean={cd.mean():.1f}  max={cd.max():.1f} m")

    print(f"\n  DBH computation: success={dbh_ok}, failed={dbh_fail}")
    print(f"  DBH vs inventory: in-range={dbh_in_range}, "
          f"out-of-range={dbh_out_range}, no-range-info={dbh_no_range}")
    print(f"\n  Total time: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
