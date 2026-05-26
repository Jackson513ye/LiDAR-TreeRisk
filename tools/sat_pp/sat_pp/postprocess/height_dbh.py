"""
Compute per-tree height (top-5 %% method) from the matched PLY and combine
with inventory attributes (DBH, species, crown circumference, etc.).

Usage::

    from sat_pp.postprocess.height_dbh import compute_height_dbh

    compute_height_dbh(
        ply_path="output/matched_trees_all.ply",
        geojson_path="data/trees.geojson",
        output_csv="output/tree_height_dbh.csv",
    )
"""

from __future__ import annotations

import csv
import json
import os

import numpy as np
from collections import defaultdict


# ------------------------------------------------------------------
# PLY parser (header-aware, finds tree_id column index automatically)
# ------------------------------------------------------------------

def _parse_ply(ply_path: str) -> dict[int, list[float]]:
    """Return ``{tree_id: [z0, z1, ...]}`` from an ASCII PLY."""
    tree_points: dict[int, list[float]] = defaultdict(list)
    tree_id_col: int | None = None

    with open(ply_path, "r") as f:
        col_idx = 0
        for line in f:
            stripped = line.strip()
            if stripped.startswith("property"):
                parts = stripped.split()
                if len(parts) >= 3 and parts[2] == "tree_id":
                    tree_id_col = col_idx
                if not stripped.startswith("property list"):
                    col_idx += 1
            if stripped == "end_header":
                break

        if tree_id_col is None:
            raise ValueError(f"PLY file {ply_path} has no 'tree_id' property")

        for i, line in enumerate(f):
            if i % 200_000 == 0 and i > 0:
                print(f"  {i:,} points...")
            parts = line.strip().split()
            z = float(parts[2])
            tid = int(parts[tree_id_col])
            tree_points[tid].append(z)

    return dict(tree_points)


# ------------------------------------------------------------------
# Height computation
# ------------------------------------------------------------------

def _compute_heights(tree_points: dict[int, list[float]]) -> dict[int, dict]:
    """Top-5 %% height for each tree."""
    heights: dict[int, dict] = {}
    for tid, z_list in tree_points.items():
        z_arr = np.array(z_list, dtype=np.float32)
        n = len(z_arr)
        top_count = max(1, int(np.ceil(n * 0.05)))
        top_z = np.sort(z_arr)[-top_count:]
        bot_count = min(5, n)
        bot_z = np.sort(z_arr)[:bot_count]
        heights[tid] = {
            "height_m": round(float(top_z.mean() - bot_z.mean()), 2),
            "z_top": round(float(top_z.mean()), 2),
            "z_base": round(float(bot_z.mean()), 2),
            "z_min": round(float(z_arr.min()), 2),
            "z_max": round(float(z_arr.max()), 2),
            "n_points": n,
        }
    return heights


# ------------------------------------------------------------------
# Inventory loader
# ------------------------------------------------------------------

def _load_inventory(geojson_path: str) -> dict[int, dict]:
    """Load tree inventory attributes keyed by integer ID."""
    with open(geojson_path) as f:
        gj = json.load(f)

    inventory: dict[int, dict] = {}
    for feat in gj["features"]:
        p = feat["properties"]
        geom = feat["geometry"]
        tid = int(p["ID"])
        if "X" in p and "Y" in p:
            x, y = p["X"], p["Y"]
        else:
            x, y = geom["coordinates"][0], geom["coordinates"][1]
        inventory[tid] = {
            "x": x,
            "y": y,
            "dbh_cm": p.get("DIAMETER") or p.get("STAMDIAMETERKLASSE"),
            "hoogte_class": p.get("HOOGTE"),
            "species": (
                p.get("BOOMSORTIMENT")
                or p.get("BOOMSOORT_WETENSCHAPPELIJ")
                or p.get("GESLACHT")
                or ""
            ),
            "species_nl": p.get("BOOMSORTIMENT_NEDERLANDS", ""),
            "genus": p.get("GESLACHT", ""),
            "plant_year": p.get("AANLEGJAAR") or p.get("LEEFTIJD"),
            "crown_circumference": p.get("KROONOMVANG", ""),
            "condition": p.get("CONDITIE", ""),
            "street": p.get("STRAAT", ""),
            "wijk": p.get("WIJK", ""),
        }
    return inventory


# ------------------------------------------------------------------
# Public API
# ------------------------------------------------------------------

CSV_FIELDS = [
    "tree_id", "x", "y",
    "height_m", "z_top", "z_base", "z_min", "z_max", "n_points",
    "dbh_cm", "hoogte_class",
    "species", "species_nl", "genus",
    "plant_year", "crown_circumference",
    "condition", "street", "wijk",
]


def compute_height_dbh(
    ply_path: str,
    geojson_path: str,
    output_csv: str,
) -> str:
    """Compute tree heights and merge with inventory; write CSV.

    Returns
    -------
    str
        Path to the written CSV file.
    """
    print("Loading tree inventory...")
    inventory = _load_inventory(geojson_path)
    print(f"  {len(inventory)} trees in inventory")

    print(f"Reading point cloud {ply_path}...")
    tree_points = _parse_ply(ply_path)
    print(f"  {len(tree_points)} matched trees in point cloud")

    print("Computing tree heights (top 5 % method)...")
    tree_heights = _compute_heights(tree_points)

    print(f"Writing {output_csv}...")
    rows: list[dict] = []
    for tid in sorted(tree_heights.keys()):
        h = tree_heights[tid]
        inv = inventory.get(tid, {})
        row = {"tree_id": tid}
        row.update({k: inv.get(k, "") for k in CSV_FIELDS if k != "tree_id" and k not in h})
        row.update(h)
        rows.append(row)

    os.makedirs(os.path.dirname(output_csv) or ".", exist_ok=True)
    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    # summary
    heights = np.array([r["height_m"] for r in rows])
    dbhs = [r["dbh_cm"] for r in rows if r.get("dbh_cm") not in ("", None, 0)]
    print(f"\nDone! {len(rows)} trees → {output_csv}")
    print(f"  Height: min={heights.min():.1f}m  max={heights.max():.1f}m  "
          f"mean={heights.mean():.1f}m  median={np.median(heights):.1f}m")
    if dbhs:
        dbh_arr = np.array(dbhs, dtype=np.float32)
        print(f"  DBH:    min={dbh_arr.min():.0f}cm  max={dbh_arr.max():.0f}cm  "
              f"mean={dbh_arr.mean():.1f}cm  ({len(dbhs)}/{len(rows)} trees)")
    return output_csv
