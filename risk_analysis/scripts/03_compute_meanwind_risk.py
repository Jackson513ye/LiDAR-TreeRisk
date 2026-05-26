#!/usr/bin/env python3
"""Step 5 — mean-wind CWS-ratio bands per direction + worst-case direction.

Uniform-intensity directional stress test (background §5): U_ref is fixed at
15.29 m/s for S1/S3/S4, so U_h_mean = U_h_cfd (the upstream CFD read-out) and
the only scenario-to-scenario variation is the CFD directional exposure
A_i_theta.

The classification variable is the CWS ratio eta = U_h_mean / CWS_min, binned
into three mean-wind CWS-ratio bands:

  Exceeding-CWS       eta >= 1.0
  Loaded-subcritical  0.70 <= eta < 1.0
  Below-loaded        eta < 0.70

n_loaded_mean = count(eta >= 0.70) is retained because Step 7's unified
directional-and-gust labels depend on it. The deprecated Low/Near-critical/High
taxonomy and the legacy final_class / scenario_label columns are NOT produced;
the final four-class labels are computed in Step 7 after gust.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path("/Volumes/Elements/thesis_data")

# Inputs (aggregate dir; byte-identical to the stage archives of Steps 3/4).
TABLES_DIR = PROJECT_ROOT / "risk_analysis/tables"
EXPOSURE_CSV = TABLES_DIR / "tree_directional_exposure.csv"
CWS_CSV = TABLES_DIR / "tree_cws_2H.csv"

# Dual-location output (background §8.2.1): stage archive first, then mirror.
STAGE_DIR = PROJECT_ROOT / "risk_analysis/results/step05_meanwind_eta_bands/tables"
AGG_DIR = TABLES_DIR
# Legacy stage dir from the deprecated loaded-count revision — purge so the two
# stage archives never disagree.
LEGACY_STAGE_DIR = PROJECT_ROOT / "risk_analysis/results/step05_meanwind_loaded_counts/tables"
LONG_FILENAME = "tree_risk_meanwind_long.csv"
SUMMARY_FILENAME = "tree_risk_meanwind_summary.csv"

U_REF_MEAN = 15.29
ETA_LOADED_THRESHOLD = 0.70
ETA_EXCEED_THRESHOLD = 1.00
DIRECTION_TO_SCENARIO = {220: "S1", 260: "S3", 300: "S4"}
SCENARIO_TO_DIRECTION = {"S1": 220, "S3": 260, "S4": 300}
SCENARIO_ORDER = ["S1", "S3", "S4"]
COUNT_ORDER = [0, 1, 2, 3]

ETA_BANDS = ["Below-loaded", "Loaded-subcritical", "Exceeding-CWS"]
BAND_ORDER = {"Below-loaded": 1, "Loaded-subcritical": 2, "Exceeding-CWS": 3}


def band_of(eta: pd.Series) -> pd.Series:
    """Vectorised eta -> band name; NaN eta stays NaN."""
    out = pd.Series(
        np.select(
            [eta.ge(ETA_EXCEED_THRESHOLD), eta.ge(ETA_LOADED_THRESHOLD)],
            ["Exceeding-CWS", "Loaded-subcritical"],
            default="Below-loaded",
        ),
        index=eta.index,
        dtype="object",
    )
    out[eta.isna()] = np.nan
    return out


def read_inputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    exposure_cols = [
        "roi_id",
        "tree_id",
        "direction_deg",
        "U_h_cfd",
        "A_i_theta",
        "valid_cfd_sample",
    ]
    cws_cols = [
        "roi_id",
        "tree_id",
        "functional_type",
        "tree_ht",
        "dbh",
        "x",
        "y",
        "CWS_min",
        "failure_mode",
        "valid_cws",
        "filter_reason",
    ]
    exposure = pd.read_csv(EXPOSURE_CSV, usecols=exposure_cols)
    cws = pd.read_csv(CWS_CSV, usecols=cws_cols)

    exposure["tree_id"] = pd.to_numeric(exposure["tree_id"], errors="raise").astype("int64")
    exposure["direction_deg"] = pd.to_numeric(
        exposure["direction_deg"], errors="raise"
    ).astype("int64")
    cws["tree_id"] = pd.to_numeric(cws["tree_id"], errors="raise").astype("int64")
    return exposure, cws


def valid_cws_trees(cws: pd.DataFrame) -> pd.DataFrame:
    """Trees whose 2H CWS passed the Step 4 filter (filter_reason == 'valid')."""
    return cws.loc[cws["valid_cws"].eq(True) & cws["filter_reason"].eq("valid")].copy()


def build_long_table(exposure: pd.DataFrame, cws: pd.DataFrame) -> pd.DataFrame:
    exposure = exposure[exposure["direction_deg"].isin(DIRECTION_TO_SCENARIO)].copy()
    exposure["scenario_id"] = exposure["direction_deg"].map(DIRECTION_TO_SCENARIO)

    cws_valid = valid_cws_trees(cws)
    merged = exposure.merge(
        cws_valid[["roi_id", "tree_id", "CWS_min"]],
        on=["roi_id", "tree_id"],
        how="inner",
        validate="many_to_one",
    )
    long = merged.loc[merged["valid_cfd_sample"].eq(True)].copy()

    long["U_ref_mean"] = U_REF_MEAN
    long["U_h_mean"] = long["U_h_cfd"]
    long["eta"] = long["U_h_mean"] / long["CWS_min"]
    long["SM"] = long["CWS_min"] - long["U_h_mean"]
    long["loaded_mean"] = long["eta"].ge(ETA_LOADED_THRESHOLD)
    long["exceed_mean"] = long["eta"].ge(ETA_EXCEED_THRESHOLD)
    long["eta_band"] = band_of(long["eta"])
    long["eta_band_order"] = long["eta_band"].map(BAND_ORDER).astype("int64")

    columns = [
        "roi_id",
        "tree_id",
        "scenario_id",
        "direction_deg",
        "U_ref_mean",
        "A_i_theta",
        "U_h_mean",
        "CWS_min",
        "eta",
        "SM",
        "loaded_mean",
        "exceed_mean",
        "eta_band",
        "eta_band_order",
    ]
    return long[columns].sort_values(["roi_id", "tree_id", "direction_deg"])


def build_summary_table(long: pd.DataFrame, cws: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    cws_valid = valid_cws_trees(cws)
    base_cols = [
        "roi_id",
        "tree_id",
        "functional_type",
        "tree_ht",
        "dbh",
        "x",
        "y",
        "CWS_min",
    ]
    summary = (
        cws_valid[base_cols].drop_duplicates(["roi_id", "tree_id"]).copy()
    )

    def wide(value_col: str, prefix: str) -> pd.DataFrame:
        w = long.pivot_table(
            index=["roi_id", "tree_id"],
            columns="scenario_id",
            values=value_col,
            aggfunc="first",
        ).reindex(columns=SCENARIO_ORDER)
        w.columns = [f"{prefix}_{c}" for c in w.columns]
        return w.reset_index()

    metrics = (
        summary.merge(wide("eta", "eta"), on=["roi_id", "tree_id"], how="left")
        .merge(wide("SM", "SM"), on=["roi_id", "tree_id"], how="left")
        .merge(wide("U_h_mean", "U_h_mean"), on=["roi_id", "tree_id"], how="left")
    )

    eta_cols = [f"eta_{s}" for s in SCENARIO_ORDER]
    sm_cols = [f"SM_{s}" for s in SCENARIO_ORDER]
    uh_cols = [f"U_h_mean_{s}" for s in SCENARIO_ORDER]
    eta_values = metrics[eta_cols]
    sm_values = metrics[sm_cols]
    uh_values = metrics[uh_cols]

    # Per-scenario eta band.
    for s in SCENARIO_ORDER:
        metrics[f"eta_band_{s}"] = band_of(metrics[f"eta_{s}"])

    metrics["n_s"] = eta_values.notna().sum(axis=1).astype("int64")
    metrics["aggregation_valid"] = metrics["n_s"].ge(2)
    metrics["n_loaded_mean"] = (
        eta_values.ge(ETA_LOADED_THRESHOLD).sum(axis=1).astype("int64")
    )
    metrics["n_exceed_mean"] = (
        eta_values.ge(ETA_EXCEED_THRESHOLD).sum(axis=1).astype("int64")
    )

    metrics["eta_max_mean"] = eta_values.max(axis=1, skipna=True)
    metrics["eta_band_max_mean"] = band_of(metrics["eta_max_mean"])
    metrics["SM_min_mean"] = sm_values.min(axis=1, skipna=True)
    metrics["U_h_max_mean"] = uh_values.max(axis=1, skipna=True)
    metrics["eta_range_mean"] = eta_values.max(axis=1, skipna=True) - eta_values.min(
        axis=1, skipna=True
    )
    with np.errstate(invalid="ignore", divide="ignore"):
        metrics["p_loaded_mean"] = metrics["n_loaded_mean"] / metrics["n_s"]
        metrics["p_exceed_mean"] = metrics["n_exceed_mean"] / metrics["n_s"]

    # Worst-case direction: argmax over the available scenarios. CWS_min does
    # not vary with direction so argmax(eta) and argmax(U_h_mean) must match.
    eta_idx = eta_values.set_axis(SCENARIO_ORDER, axis=1).idxmax(axis=1, skipna=True)
    uh_idx = uh_values.set_axis(SCENARIO_ORDER, axis=1).idxmax(axis=1, skipna=True)
    metrics["max_eta_scenario_id"] = eta_idx
    metrics["max_U_h_scenario_id"] = uh_idx
    metrics["max_eta_direction_deg"] = eta_idx.map(SCENARIO_TO_DIRECTION).astype("Int64")
    metrics["max_U_h_direction_deg"] = uh_idx.map(SCENARIO_TO_DIRECTION).astype("Int64")

    # Audit: per-tree max-eta direction vs max-U_h direction (expected identical).
    mism_mask = (
        metrics["aggregation_valid"]
        & metrics["max_eta_scenario_id"].notna()
        & metrics["max_U_h_scenario_id"].notna()
        & (metrics["max_eta_scenario_id"] != metrics["max_U_h_scenario_id"])
    )
    n_dir_mismatch = int(mism_mask.sum())

    # Multi-scenario aggregates require >= 2 valid scenarios; otherwise NaN the
    # aggregate fields (the integer counts stay well-defined over n_s scenarios).
    invalid_agg = ~metrics["aggregation_valid"]
    float_aggregates = [
        "eta_max_mean",
        "SM_min_mean",
        "U_h_max_mean",
        "eta_range_mean",
        "p_loaded_mean",
        "p_exceed_mean",
    ]
    metrics.loc[invalid_agg, float_aggregates] = np.nan
    metrics.loc[invalid_agg, "eta_band_max_mean"] = np.nan
    for col in ["max_eta_scenario_id", "max_U_h_scenario_id"]:
        metrics.loc[invalid_agg, col] = np.nan
    for col in ["max_eta_direction_deg", "max_U_h_direction_deg"]:
        metrics.loc[invalid_agg, col] = pd.NA

    columns = [
        "roi_id",
        "tree_id",
        "functional_type",
        "tree_ht",
        "dbh",
        "x",
        "y",
        "CWS_min",
        *eta_cols,
        *sm_cols,
        *[f"eta_band_{s}" for s in SCENARIO_ORDER],
        *uh_cols,
        "eta_max_mean",
        "eta_band_max_mean",
        "SM_min_mean",
        "U_h_max_mean",
        "eta_range_mean",
        "max_eta_scenario_id",
        "max_eta_direction_deg",
        "max_U_h_scenario_id",
        "max_U_h_direction_deg",
        "n_s",
        "n_loaded_mean",
        "n_exceed_mean",
        "p_loaded_mean",
        "p_exceed_mean",
        "aggregation_valid",
    ]
    return metrics[columns].sort_values(["roi_id", "tree_id"]), n_dir_mismatch


def print_count_table(
    df: pd.DataFrame, index_cols: list[str], value_col: str, order: list
) -> None:
    counts = (
        df.groupby(index_cols + [value_col])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=order, fill_value=0)
    )
    print(counts.to_string())


def print_self_checks(
    exposure: pd.DataFrame,
    cws: pd.DataFrame,
    long: pd.DataFrame,
    summary: pd.DataFrame,
    n_dir_mismatch: int,
) -> None:
    cws_valid = valid_cws_trees(cws)
    expected_rows = (
        exposure.loc[
            exposure["direction_deg"].isin(DIRECTION_TO_SCENARIO)
            & exposure["valid_cfd_sample"].eq(True)
        ]
        .merge(cws_valid[["roi_id", "tree_id"]], on=["roi_id", "tree_id"], how="inner")
        .shape[0]
    )

    print("=== Step 5 mean-wind CWS-ratio band self-checks ===")
    print(f"Exposure input rows: {len(exposure):,} from {EXPOSURE_CSV}")
    print(f"CWS input rows: {len(cws):,} from {CWS_CSV}")
    print(
        f"U_ref_mean fixed at {U_REF_MEAN} m/s for S1/S3/S4 "
        "(uniform-intensity directional stress test; U_h_mean = U_h_cfd)"
    )
    print(
        f"Bands: Exceeding-CWS eta>={ETA_EXCEED_THRESHOLD:.2f}, "
        f"Loaded-subcritical {ETA_LOADED_THRESHOLD:.2f}<=eta<{ETA_EXCEED_THRESHOLD:.2f}, "
        f"Below-loaded eta<{ETA_LOADED_THRESHOLD:.2f}"
    )
    print(f"Valid CWS trees retained: {len(cws_valid):,}")
    print(f"Long table rows: {len(long):,} (expected {expected_rows:,})")
    print(f"Summary table rows: {len(summary):,}")
    print(f"ROIs discovered: {sorted(summary['roi_id'].unique())}")

    print("\n--- eta_band frequency by ROI and scenario (long) ---")
    band_freq = (
        long.groupby(["roi_id", "scenario_id", "eta_band"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=ETA_BANDS, fill_value=0)
    )
    print(band_freq.to_string())

    print("\n--- eta_band_max_mean frequency by ROI (aggregation_valid only) ---")
    agg = summary.loc[summary["aggregation_valid"]]
    band_max_freq = (
        agg.groupby(["roi_id", "eta_band_max_mean"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=ETA_BANDS, fill_value=0)
    )
    print(band_max_freq.to_string())

    print("\n--- band-vs-loaded/exceed consistency by ROI x scenario ---")
    chk = (
        long.assign(
            loaded_or_exceed=long["eta_band"].isin(
                ["Loaded-subcritical", "Exceeding-CWS"]
            )
        )
        .groupby(["roi_id", "scenario_id"])
        .agg(
            n_band_loaded=("loaded_or_exceed", "sum"),
            n_loaded_mean=("loaded_mean", "sum"),
            n_band_exceed=("eta_band", lambda s: int((s == "Exceeding-CWS").sum())),
            n_exceed_mean=("exceed_mean", "sum"),
        )
        .reset_index()
    )
    chk["loaded_ok"] = chk["n_band_loaded"] == chk["n_loaded_mean"]
    chk["exceed_ok"] = chk["n_band_exceed"] == chk["n_exceed_mean"]
    print(chk.to_string(index=False))

    print("\n--- n_loaded_mean distribution by ROI (aggregation_valid only) ---")
    print_count_table(agg, ["roi_id"], "n_loaded_mean", COUNT_ORDER)
    print("\n--- n_exceed_mean distribution by ROI (aggregation_valid only) ---")
    print_count_table(agg, ["roi_id"], "n_exceed_mean", COUNT_ORDER)

    print("\n--- eta global distribution ---")
    eta = long["eta"].dropna()
    q = eta.quantile([0, 0.05, 0.50, 0.95, 1.0])
    print(
        f"min={q.loc[0]:.6f}, 5%={q.loc[0.05]:.6f}, "
        f"50%={q.loc[0.50]:.6f}, 95%={q.loc[0.95]:.6f}, max={q.loc[1.0]:.6f}"
    )

    print("\n--- five-row formula check (eta = U_h/CWS_min; SM = CWS_min - U_h) ---")
    sample = long.sample(n=min(5, len(long)), random_state=20260507).copy()
    sample["eta_check"] = sample["U_h_mean"] / sample["CWS_min"]
    sample["SM_check"] = sample["CWS_min"] - sample["U_h_mean"]
    sample["eta_abs_diff"] = (sample["eta"] - sample["eta_check"]).abs()
    sample["SM_abs_diff"] = (sample["SM"] - sample["SM_check"]).abs()
    print(
        sample[
            [
                "roi_id",
                "tree_id",
                "scenario_id",
                "U_h_mean",
                "CWS_min",
                "eta",
                "eta_check",
                "eta_abs_diff",
                "eta_band",
                "SM",
                "SM_check",
                "SM_abs_diff",
            ]
        ].to_string(index=False)
    )

    warnings = []
    if long["eta"].lt(0).any():
        warnings.append(f"eta < 0 rows in long table: {int(long['eta'].lt(0).sum())}")
    if long["eta"].isna().any():
        warnings.append(f"eta NaN rows in long table: {int(long['eta'].isna().sum())}")
    if not bool(chk["loaded_ok"].all()):
        warnings.append("band loaded-or-exceed count != loaded_mean count somewhere")
    if not bool(chk["exceed_ok"].all()):
        warnings.append("band Exceeding-CWS count != exceed_mean count somewhere")
    band_consistent = agg.loc[
        agg["eta_band_max_mean"].notna()
        & (agg["eta_band_max_mean"] != band_of(agg["eta_max_mean"]))
    ]
    if not band_consistent.empty:
        warnings.append(
            f"eta_band_max_mean inconsistent with eta_max_mean: {len(band_consistent)}"
        )
    if n_dir_mismatch:
        warnings.append(
            f"max_eta_direction_deg != max_U_h_direction_deg for {n_dir_mismatch} "
            "aggregation_valid trees (unexpected: CWS_min is direction-invariant)"
        )
    if len(long) != expected_rows:
        warnings.append("Long row count != expected valid-scenario count.")

    print("\n--- warnings ---")
    if warnings:
        for w in warnings:
            print(f"WARNING: {w}")
    else:
        print("No band/eta/sign/aggregation/direction warnings.")

    print("\n--- Dual-location output check ---")
    for name in (LONG_FILENAME, SUMMARY_FILENAME):
        stage_p, agg_p = STAGE_DIR / name, AGG_DIR / name
        ok = stage_p.exists() and agg_p.exists()
        same = ok and stage_p.read_bytes() == agg_p.read_bytes()
        ns = (sum(1 for _ in stage_p.open()) - 1) if stage_p.exists() else -1
        na = (sum(1 for _ in agg_p.open()) - 1) if agg_p.exists() else -1
        print(
            f"{name}: stage={stage_p.exists()} agg={agg_p.exists()} "
            f"rows(stage/agg)={ns}/{na} byte-identical={same}"
        )


def remove_stale_outputs() -> None:
    """Redo-experiment rule: delete prior CSVs in stage + aggregate + legacy."""
    for directory in (STAGE_DIR, AGG_DIR, LEGACY_STAGE_DIR):
        for name in (LONG_FILENAME, SUMMARY_FILENAME):
            path = directory / name
            if path.exists():
                path.unlink()
                print(f"Removed stale output: {path}")


def main() -> None:
    STAGE_DIR.mkdir(parents=True, exist_ok=True)
    AGG_DIR.mkdir(parents=True, exist_ok=True)
    remove_stale_outputs()

    exposure, cws = read_inputs()
    long = build_long_table(exposure, cws)
    summary, n_dir_mismatch = build_summary_table(long, cws)

    # Write the stage archive first, then mirror byte-for-byte to the aggregate dir.
    long.to_csv(STAGE_DIR / LONG_FILENAME, index=False)
    summary.to_csv(STAGE_DIR / SUMMARY_FILENAME, index=False)
    for name in (LONG_FILENAME, SUMMARY_FILENAME):
        shutil.copyfile(STAGE_DIR / name, AGG_DIR / name)

    print_self_checks(exposure, cws, long, summary, n_dir_mismatch)


if __name__ == "__main__":
    main()
