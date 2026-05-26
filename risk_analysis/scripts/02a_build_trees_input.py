#!/usr/bin/env python3
"""Build the all-ROI ForestGALES input table for Stage-1 Step 4."""

from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path("/Volumes/Elements/thesis_data")
TREE_PARAMS_CSV = (
    PROJECT_ROOT
    / "roi_tree/tree_param_work/tree_parameters/tree_parameters_all_rois.csv"
)
EXPOSURE_CSV = PROJECT_ROOT / "risk_analysis/tables/tree_directional_exposure.csv"

# Dual-location output (Background §8.2.1): write the stage archive first, then
# mirror byte-for-byte to the compatibility aggregate directory.
STAGE_DIR = PROJECT_ROOT / "risk_analysis/results/step04_cws_2H/tables"
AGG_DIR = PROJECT_ROOT / "risk_analysis/tables"
ALL_ROIS_FILENAME = "trees_input_all_rois.csv"


SPECIAL_U2 = {
    "Acer platanoides 'Globosum'",
    "Betula pendula 'Youngii'",
}

U1_GENERA = {
    "Acer",
    "Quercus",
    "Fraxinus",
    "Tilia",
    "Ulmus",
    "Platanus",
    "Aesculus",
    "Fagus",
    "Alnus",
    "Carpinus",
    "Populus",
    "Liquidambar",
    "Castanea",
    "Robinia",
    "Gleditsia",
    "Styphnolobium",
    "Betula",
    "Corylus",
}

U2_GENERA = {
    "Prunus",
    "Sorbus",
    "Crataegus",
    "Malus",
    "Pyrus",
    "Laburnum",
    "Euonymus",
    "Magnolia",
    "Frangula",
    "Parrotia",
    "Cercis",
}

U3_GENERA = {"Salix"}
U4_GENERA = {"Pinus", "Metasequoia"}
FUNCTIONAL_TYPES = ["U1", "U2", "U3", "U4", "Unmapped"]


def map_functional_type(species: object) -> str:
    if not isinstance(species, str) or not species.strip():
        return "Unmapped"

    name = species.strip()
    if name in SPECIAL_U2:
        return "U2"

    genus = name.split()[0]
    if genus in U3_GENERA:
        return "U3"
    if genus in U4_GENERA:
        return "U4"
    if genus in U2_GENERA:
        return "U2"
    if genus in U1_GENERA:
        return "U1"
    return "Unmapped"


def remove_stale_outputs() -> None:
    """Redo-experiment rule: delete prior input CSVs in both locations first."""
    names = [ALL_ROIS_FILENAME] + [
        f"trees_input_{roi}.csv" for roi in ("roi1", "roi2", "roi3")
    ]
    for directory in (STAGE_DIR, AGG_DIR):
        for name in names:
            path = directory / name
            if path.exists():
                path.unlink()
                print(f"Removed stale output: {path}")


def main() -> None:
    STAGE_DIR.mkdir(parents=True, exist_ok=True)
    AGG_DIR.mkdir(parents=True, exist_ok=True)
    remove_stale_outputs()

    tree_cols = [
        "roi",
        "tree_id",
        "species",
        "height_m",
        "dbh_inventory_cm",
        "crown_diam_m",
        "crown_depth_m",
    ]
    trees = pd.read_csv(TREE_PARAMS_CSV, usecols=tree_cols)
    trees["tree_id"] = pd.to_numeric(trees["tree_id"], errors="raise").astype("int64")

    exposure = pd.read_csv(
        EXPOSURE_CSV,
        usecols=["roi_id", "tree_id", "x", "y"],
    )
    exposure["tree_id"] = pd.to_numeric(
        exposure["tree_id"], errors="raise"
    ).astype("int64")
    coords = (
        exposure.drop_duplicates(["roi_id", "tree_id"])[
            ["roi_id", "tree_id", "x", "y"]
        ]
        .copy()
        .rename(columns={"roi_id": "roi"})
    )

    out = trees.merge(coords, on=["roi", "tree_id"], how="left", validate="one_to_one")
    out["functional_type"] = out["species"].map(map_functional_type)
    out = out.rename(
        columns={
            "roi": "roi_id",
            "height_m": "tree_ht",
            "dbh_inventory_cm": "dbh",
            "crown_diam_m": "cr_width",
            "crown_depth_m": "cr_depth",
        }
    )

    columns = [
        "roi_id",
        "tree_id",
        "functional_type",
        "tree_ht",
        "dbh",
        "cr_width",
        "cr_depth",
        "x",
        "y",
    ]
    out = out[columns].sort_values(["roi_id", "tree_id"])

    # Write the stage archive first, then mirror byte-for-byte to the aggregate dir.
    written = [ALL_ROIS_FILENAME] + [
        f"trees_input_{roi_id}.csv" for roi_id in sorted(out["roi_id"].unique())
    ]
    out.to_csv(STAGE_DIR / ALL_ROIS_FILENAME, index=False)
    for roi_id, roi_df in out.groupby("roi_id", sort=True):
        roi_df.to_csv(STAGE_DIR / f"trees_input_{roi_id}.csv", index=False)
    for name in written:
        shutil.copyfile(STAGE_DIR / name, AGG_DIR / name)

    mapped = out["functional_type"].isin(["U1", "U2", "U3", "U4"])
    missing_xy = out[["x", "y"]].isna().any(axis=1)

    print("=== Step 4A TMC input build ===")
    print(f"Input tree parameters: {len(trees):,} rows from {TREE_PARAMS_CSV}")
    print(f"Input exposure coordinates: {len(coords):,} unique tree rows from {EXPOSURE_CSV}")
    print(f"Stage archive dir: {STAGE_DIR}")
    print(f"Aggregate dir:     {AGG_DIR}")
    print("Files written (both locations): " + ", ".join(written))
    print(f"Output rows: {len(out):,}")
    print("\n--- functional_type by ROI ---")
    ft_counts = (
        out.groupby(["roi_id", "functional_type"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=FUNCTIONAL_TYPES, fill_value=0)
    )
    print(ft_counts.to_string())
    print("\n--- coordinate completeness ---")
    print(f"Rows with missing x/y: {int(missing_xy.sum())}")
    if missing_xy.any():
        print(out.loc[missing_xy, ["roi_id", "tree_id", "functional_type"]].to_string(index=False))
    print(f"Rows mapped to U1-U4: {int(mapped.sum())}")

    print("\n--- Dual-location output check ---")
    for name in written:
        stage_p, agg_p = STAGE_DIR / name, AGG_DIR / name
        ok = stage_p.exists() and agg_p.exists()
        same = ok and stage_p.read_bytes() == agg_p.read_bytes()
        n_rows = (sum(1 for _ in stage_p.open()) - 1) if stage_p.exists() else -1
        print(
            f"{name}: stage={stage_p.exists()} agg={agg_p.exists()} "
            f"rows={n_rows} byte-identical={same}"
        )


if __name__ == "__main__":
    main()
