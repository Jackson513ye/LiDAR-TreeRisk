"""Step 13a — Equal-range Morris design (7 params, all [0.90, 1.10]).

Generates one shared Morris design (k=7, p=6, r=20, seed=20260515) → 160 evals
replicated across all 60 selected trees → 9600 input rows.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from SALib.sample.morris import sample as morris_sample

PROJECT_ROOT = Path("/Volumes/Elements/thesis_data")
TABLES_DIR = PROJECT_ROOT / "risk_analysis/tables"

SAMPLE_CSV = TABLES_DIR / "morris_sample_60_trees.csv"
TREES_INPUT_CSV = TABLES_DIR / "trees_input_all_rois.csv"

OUT_RANGES = TABLES_DIR / "morris13_equalrange_parameter_ranges.csv"
OUT_DESIGN = TABLES_DIR / "morris13_equalrange_design.csv"
OUT_EVAL_INPUTS = TABLES_DIR / "morris13_equalrange_evaluation_inputs.csv"

PARAM_NAMES = [
    "m_DBH", "m_MOR", "m_root", "lambda_A",
    "m_cr_width", "m_cr_depth", "m_tree_ht",
]
PARAM_BOUNDS = [[0.90, 1.10]] * len(PARAM_NAMES)
NUM_LEVELS = 6
NUM_TRAJ = 20
SEED = 20260515

ACTS_ON = {
    "m_DBH":      "TMC: target tree dbh' = m_DBH * dbh",
    "m_MOR":      "Species template MOR (sp_urban$mor)",
    "m_root":     "Species template root anchorage (sp_urban$c_reg_soil_1_rd_1)",
    "lambda_A":   "Post-process: A_theta multiplier (does NOT affect CWS)",
    "m_cr_width": "TMC: target tree cr_width' = m_cr_width * cr_width",
    "m_cr_depth": "TMC: target tree cr_depth' = m_cr_depth * cr_depth",
    "m_tree_ht":  "TMC: target tree tree_ht' = m_tree_ht * tree_ht; elev_ht' = 1.05 * tree_ht'",
}


def main() -> None:
    problem = {"num_vars": len(PARAM_NAMES), "names": PARAM_NAMES, "bounds": PARAM_BOUNDS}

    pd.DataFrame({
        "parameter": PARAM_NAMES,
        "low":  [b[0] for b in PARAM_BOUNDS],
        "high": [b[1] for b in PARAM_BOUNDS],
        "acts_on": [ACTS_ON[p] for p in PARAM_NAMES],
    }).to_csv(OUT_RANGES, index=False)

    X = morris_sample(problem, N=NUM_TRAJ, num_levels=NUM_LEVELS, seed=SEED)
    n_eval = X.shape[0]
    assert n_eval == NUM_TRAJ * (problem["num_vars"] + 1) == 160, n_eval

    design = pd.DataFrame(X, columns=PARAM_NAMES)
    design.insert(0, "eval_id", np.arange(n_eval))
    design.insert(1, "trajectory_id", np.repeat(np.arange(NUM_TRAJ), problem["num_vars"] + 1))
    design.insert(2, "step_id", np.tile(np.arange(problem["num_vars"] + 1), NUM_TRAJ))
    design.to_csv(OUT_DESIGN, index=False)

    sample = pd.read_csv(SAMPLE_CSV)
    base = pd.read_csv(TREES_INPUT_CSV)
    needed = ["roi_id", "tree_id", "functional_type", "tree_ht", "dbh",
              "cr_width", "cr_depth", "x", "y"]
    base = base[needed].copy()
    sample_geom = sample[["roi_id", "tree_id"]].merge(base, on=["roi_id", "tree_id"], how="left")
    if sample_geom["dbh"].isna().any():
        n = sample_geom["dbh"].isna().sum()
        raise RuntimeError(f"Missing geometry for {n} sample trees")

    sample_geom["join_key"] = 1
    dj = design.copy(); dj["join_key"] = 1
    expanded = sample_geom.merge(dj, on="join_key").drop(columns="join_key")

    expanded = expanded.rename(columns={
        "dbh": "dbh_base", "cr_width": "cr_width_base",
        "cr_depth": "cr_depth_base", "tree_ht": "tree_ht_base",
    })
    expanded["dbh_perturbed"]      = expanded["dbh_base"]      * expanded["m_DBH"]
    expanded["cr_width_perturbed"] = expanded["cr_width_base"] * expanded["m_cr_width"]
    expanded["cr_depth_perturbed"] = expanded["cr_depth_base"] * expanded["m_cr_depth"]
    expanded["tree_ht_perturbed"]  = expanded["tree_ht_base"]  * expanded["m_tree_ht"]

    cols = [
        "roi_id", "tree_id", "eval_id", "trajectory_id", "step_id",
        "functional_type",
        "tree_ht_base", "tree_ht_perturbed",
        "dbh_base", "dbh_perturbed",
        "cr_width_base", "cr_width_perturbed",
        "cr_depth_base", "cr_depth_perturbed",
        "x", "y",
    ] + PARAM_NAMES
    expanded = expanded[cols].sort_values(["roi_id", "tree_id", "eval_id"]).reset_index(drop=True)
    expanded.to_csv(OUT_EVAL_INPUTS, index=False)

    print(f"[design] params: {PARAM_NAMES}")
    print(f"[design] N trajectories = {NUM_TRAJ}, levels = {NUM_LEVELS}, evals/tree = {n_eval}")
    print(f"[design] sample trees: {len(sample_geom)}")
    print(f"[design] expanded rows: {len(expanded)}  (expect {len(sample_geom)*n_eval})")
    print("\n[outputs]")
    for p in [OUT_RANGES, OUT_DESIGN, OUT_EVAL_INPUTS]:
        print(f"  OK  {p}")


if __name__ == "__main__":
    main()
