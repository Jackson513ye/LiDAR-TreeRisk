#!/usr/bin/env python3
"""Compute per-tree directional CFD exposure factors for Stage-1 Step 3."""

from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path("/Volumes/Elements/thesis_data")
WIND_SAMPLES_CSV = PROJECT_ROOT / "roi_tree/extracted_results/all_roi_wind_point_samples.csv"
TREE_PARAMS_CSV = (
    PROJECT_ROOT
    / "roi_tree/tree_param_work/tree_parameters/tree_parameters_all_rois.csv"
)

# Dual-location output (Background §8.2.1). The stage archive is written first,
# then mirrored byte-for-byte to the compatibility aggregate directory.
OUTPUT_FILENAME = "tree_directional_exposure.csv"
STAGE_DIR = PROJECT_ROOT / "risk_analysis/results/step03_directional_exposure/tables"
AGG_DIR = PROJECT_ROOT / "risk_analysis/tables"
STAGE_CSV = STAGE_DIR / OUTPUT_FILENAME
AGG_CSV = AGG_DIR / OUTPUT_FILENAME

DIRECTIONS_DEG = [220, 260, 300]
U_REF_CFD = 15.29
COORD_TOLERANCE_M = 1e-9


# Genus lists mirror the local ForestGALES tree-input builder, which expands the
# U1/U2 comments in FGtest/scripts/02_species_templates.R for Dutch street trees.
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
FUNCTIONAL_TYPE_ORDER = ["U1", "U2", "U3", "U4", "Unmapped"]


def map_functional_type(species: object) -> str:
    """Map a scientific species name to U1-U4, or Unmapped."""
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


def read_inputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    wind_cols = ["roi", "tree_id", "x", "y", "dd", "U_horiz", "sample_status"]
    tree_cols = [
        "roi",
        "tree_id",
        "species",
        "height_m",
        "dbh_inventory_cm",
        "crown_diam_m",
        "crown_depth_m",
    ]

    wind = pd.read_csv(WIND_SAMPLES_CSV, usecols=wind_cols)
    trees = pd.read_csv(TREE_PARAMS_CSV, usecols=tree_cols)

    wind["tree_id"] = pd.to_numeric(wind["tree_id"], errors="raise").astype("int64")
    wind["dd"] = pd.to_numeric(wind["dd"], errors="raise").astype("int64")
    trees["tree_id"] = pd.to_numeric(trees["tree_id"], errors="raise").astype("int64")

    return wind, trees


def aggregate_wind(wind: pd.DataFrame) -> pd.DataFrame:
    ok = wind.loc[wind["sample_status"].eq("ok")].copy()
    grouped = (
        ok.groupby(["roi", "tree_id", "dd"], as_index=False)
        .agg(U_h_cfd=("U_horiz", "mean"), n_sample_points=("U_horiz", "size"))
    )
    grouped["A_i_theta"] = grouped["U_h_cfd"] / U_REF_CFD
    return grouped


def compute_tree_coordinates(wind: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    coord_stats = (
        wind.groupby(["roi", "tree_id"], as_index=False)
        .agg(
            x=("x", "mean"),
            y=("y", "mean"),
            x_min=("x", "min"),
            x_max=("x", "max"),
            y_min=("y", "min"),
            y_max=("y", "max"),
            n_coord_rows=("x", "size"),
        )
    )
    coord_stats["coord_dx"] = coord_stats["x_max"] - coord_stats["x_min"]
    coord_stats["coord_dy"] = coord_stats["y_max"] - coord_stats["y_min"]
    inconsistent = coord_stats.loc[
        coord_stats["coord_dx"].abs().gt(COORD_TOLERANCE_M)
        | coord_stats["coord_dy"].abs().gt(COORD_TOLERANCE_M)
    ].copy()

    coords = coord_stats[["roi", "tree_id", "x", "y"]].copy()
    return coords, inconsistent


def build_output(
    trees: pd.DataFrame,
    wind_grouped: pd.DataFrame,
    coords: pd.DataFrame,
) -> pd.DataFrame:
    grid = trees[["roi", "tree_id"]].drop_duplicates().merge(
        pd.DataFrame({"dd": DIRECTIONS_DEG}), how="cross"
    )

    out = grid.merge(wind_grouped, on=["roi", "tree_id", "dd"], how="left")
    out = out.merge(trees, on=["roi", "tree_id"], how="left", validate="many_to_one")
    out = out.merge(coords, on=["roi", "tree_id"], how="left", validate="many_to_one")

    out["U_ref_cfd"] = U_REF_CFD
    out["n_sample_points"] = out["n_sample_points"].fillna(0).astype("int64")
    out["valid_cfd_sample"] = out["n_sample_points"].ge(1)
    out["A_i_theta"] = out["U_h_cfd"] / U_REF_CFD
    out["functional_type"] = out["species"].map(map_functional_type)

    out = out.rename(
        columns={
            "roi": "roi_id",
            "dd": "direction_deg",
            "height_m": "tree_height",
            "dbh_inventory_cm": "dbh",
            "crown_diam_m": "crown_width",
            "crown_depth_m": "crown_depth",
        }
    )

    columns = [
        "roi_id",
        "tree_id",
        "direction_deg",
        "U_ref_cfd",
        "U_h_cfd",
        "A_i_theta",
        "n_sample_points",
        "tree_height",
        "dbh",
        "functional_type",
        "crown_width",
        "crown_depth",
        "x",
        "y",
        "valid_cfd_sample",
    ]
    return out[columns].sort_values(["roi_id", "tree_id", "direction_deg"])


def print_self_checks(
    out: pd.DataFrame,
    trees: pd.DataFrame,
    wind: pd.DataFrame,
    inconsistent_coords: pd.DataFrame,
) -> None:
    print("=== Step 3 directional exposure self-checks ===")
    print(f"Input wind samples: {len(wind):,} rows from {WIND_SAMPLES_CSV}")
    print(f"Input tree parameters: {len(trees):,} rows from {TREE_PARAMS_CSV}")
    print(f"Output rows: {len(out):,}")
    print(f"Stage archive CSV: {STAGE_CSV}")
    print(f"Aggregate CSV:     {AGG_CSV}")

    print("\n--- Row counts by ROI and direction ---")
    row_counts = (
        out.groupby(["roi_id", "direction_deg"]).size().rename("n_rows").reset_index()
    )
    expected = trees.groupby("roi").size().rename("expected_tree_count")
    row_counts = row_counts.merge(expected, left_on="roi_id", right_index=True, how="left")
    print(row_counts.to_string(index=False))

    print("\n--- invalid CFD sample counts by ROI and direction ---")
    invalid_counts = (
        out.loc[~out["valid_cfd_sample"]]
        .groupby(["roi_id", "direction_deg"])
        .size()
        .rename("invalid_count")
        .reset_index()
    )
    all_pairs = pd.MultiIndex.from_product(
        [sorted(out["roi_id"].unique()), DIRECTIONS_DEG],
        names=["roi_id", "direction_deg"],
    ).to_frame(index=False)
    invalid_counts = all_pairs.merge(
        invalid_counts, on=["roi_id", "direction_deg"], how="left"
    ).fillna({"invalid_count": 0})
    invalid_counts["invalid_count"] = invalid_counts["invalid_count"].astype("int64")
    print(invalid_counts.to_string(index=False))

    print("\n--- A_i_theta global summary ---")
    a = out["A_i_theta"].dropna()
    if a.empty:
        print("A_i_theta has no valid values.")
    else:
        print(
            f"min={a.min():.6f}, median={a.median():.6f}, max={a.max():.6f}"
        )

    print("\n--- U_h_cfd vs A_i_theta correlation ---")
    valid = out[["U_h_cfd", "A_i_theta"]].dropna()
    if len(valid) >= 2:
        corr = valid["U_h_cfd"].corr(valid["A_i_theta"])
        print(f"corr={corr:.12f}")
    else:
        print("corr=NA (fewer than 2 valid CFD samples)")

    print("\n--- Coordinate consistency across directions ---")
    print(f"inconsistent (roi, tree_id) coordinate groups: {len(inconsistent_coords)}")
    if not inconsistent_coords.empty:
        preview = inconsistent_coords[
            ["roi", "tree_id", "coord_dx", "coord_dy", "n_coord_rows"]
        ].head(20)
        print(preview.to_string(index=False))
    missing_coords = out[["roi_id", "tree_id", "x", "y"]].drop_duplicates()
    missing_coords = missing_coords[missing_coords[["x", "y"]].isna().any(axis=1)]
    print(f"trees with missing wind-sample coordinates: {len(missing_coords)}")
    if not missing_coords.empty:
        print(missing_coords[["roi_id", "tree_id"]].to_string(index=False))

    print("\n--- functional_type frequency by ROI ---")
    ft_counts = (
        out[["roi_id", "tree_id", "functional_type"]]
        .drop_duplicates()
        .groupby(["roi_id", "functional_type"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=FUNCTIONAL_TYPE_ORDER, fill_value=0)
    )
    print(ft_counts.to_string())

    print("\n--- Dual-location output check ---")
    for label, path in (("stage archive", STAGE_CSV), ("aggregate", AGG_CSV)):
        if path.exists():
            n_rows = sum(1 for _ in path.open()) - 1
            print(f"{label}: exists, {n_rows:,} data rows -> {path}")
        else:
            print(f"{label}: MISSING -> {path}")
    if STAGE_CSV.exists() and AGG_CSV.exists():
        stage_bytes = STAGE_CSV.read_bytes()
        agg_bytes = AGG_CSV.read_bytes()
        same = stage_bytes == agg_bytes
        stage_n = sum(1 for _ in STAGE_CSV.open()) - 1
        agg_n = sum(1 for _ in AGG_CSV.open()) - 1
        print(
            f"row counts equal: {stage_n == agg_n} "
            f"(stage={stage_n:,}, aggregate={agg_n:,}); "
            f"byte-identical: {same}"
        )


def remove_stale_outputs() -> None:
    """Redo-experiment rule: delete prior CSVs in both locations first."""
    for path in (STAGE_CSV, AGG_CSV):
        if path.exists():
            path.unlink()
            print(f"Removed stale output: {path}")


def main() -> None:
    STAGE_DIR.mkdir(parents=True, exist_ok=True)
    AGG_DIR.mkdir(parents=True, exist_ok=True)
    remove_stale_outputs()

    wind, trees = read_inputs()
    duplicate_tree_keys = trees.duplicated(["roi", "tree_id"]).sum()
    if duplicate_tree_keys:
        raise ValueError(f"Duplicate (roi, tree_id) rows in tree parameters: {duplicate_tree_keys}")

    wind_grouped = aggregate_wind(wind)
    coords, inconsistent_coords = compute_tree_coordinates(wind)
    out = build_output(trees, wind_grouped, coords)

    # Write the stage archive first, then mirror byte-for-byte to the aggregate dir.
    out.to_csv(STAGE_CSV, index=False)
    shutil.copyfile(STAGE_CSV, AGG_CSV)

    print_self_checks(out, trees, wind, inconsistent_coords)


if __name__ == "__main__":
    main()
