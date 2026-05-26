#!/usr/bin/env python3
"""Step 7 - Gust-adjusted directional stress test + unified directional-and-gust label.

Builds on the Stage-1 uniform-intensity mean-wind directional stress test
(U_ref_mean fixed at 15.29 m/s) by introducing scenario-specific KNMI gust
factors G_s. This is a deterministic stress test: it tells which trees that were
NOT mean-wind loaded get pushed to eta >= 0.70 under gust.

The deprecated Low/Near-critical/High taxonomy and the final_class /
scenario_label columns are NOT produced or consumed. The only label output is
the unified directional-and-gust label.

Inputs (Stage-1, not modified):
  tables/tree_directional_exposure.csv
  tables/tree_cws_2H.csv
  tables/tree_risk_meanwind_long.csv
  tables/tree_risk_meanwind_summary.csv
KNMI:
  data/KNMI/data/openfoam/scenario_summary.txt
  data/KNMI/data/processed/storm_poly_stats.json

Dual-location output (background §8.2.1): stage archive first, then mirror.
"""

from __future__ import annotations

import importlib.util
import json
import re
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path("/Volumes/Elements/thesis_data")
RISK_ROOT = PROJECT_ROOT / "risk_analysis"

# Inputs (aggregate dir; byte-identical to the Stage-1 stage archives).
TABLES_DIR = RISK_ROOT / "tables"
FIGURES_DIR = RISK_ROOT / "figures"

# Dual-location output targets.
AGG_TBL_DIR = TABLES_DIR
AGG_FIG_DIR = FIGURES_DIR
STAGE_TBL_DIR = RISK_ROOT / "results/step07_gust_unified_labels/tables"
STAGE_FIG_DIR = RISK_ROOT / "results/step07_gust_unified_labels/figures"

KNMI_SUMMARY = PROJECT_ROOT / "data/KNMI/data/openfoam/scenario_summary.txt"
KNMI_STATS = PROJECT_ROOT / "data/KNMI/data/processed/storm_poly_stats.json"

COMMON_PATH = Path(__file__).with_name("04_common.py")
spec = importlib.util.spec_from_file_location("step6_common", COMMON_PATH)
common = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(common)

U_REF_MEAN = 15.29  # Stage-1 main-result reference (m/s), fixed across scenarios

SCENARIO_DEFS = [
    ("S1", 220, "S1_SW"),
    ("S3", 260, "S3_WSW2"),
    ("S4", 300, "S4_WNW"),  # extrapolated; FF/FX/G fall back to S3
]

ETA_LOADED = 0.70
ETA_EXCEED = 1.0

UNIFIED_LABELS = [
    "Omnidirectionally-loaded",
    "Directionally-loaded",
    "Gust-sensitive",
    "Robust-low",
]
UNIFIED_COLORS = {
    "Omnidirectionally-loaded": "#b5402f",
    "Directionally-loaded": "#e7a13d",
    "Gust-sensitive": "#3f7da6",
    "Robust-low": "#9fb0bc",
}
LOADED_CAT_ORDER = ["loaded_0", "loaded_1", "loaded_2plus"]
LOADED_CAT_LABEL = {
    "loaded_0": "n_loaded_mean = 0",
    "loaded_1": "n_loaded_mean = 1",
    "loaded_2plus": "n_loaded_mean = 2-3",
}

TABLE_NAMES = [
    "scenario_wind_gust_factors.csv",
    "tree_risk_gust_long.csv",
    "tree_risk_gust_summary.csv",
    "gust_transition_matrix.csv",
    "gust_sensitive_counts_by_roi.csv",
]
FIGURE_NAMES = [
    "gust_transition_matrix.png",
    "gust_sensitive_counts_by_roi.png",
    "gust_label_map_all_rois.png",
]
# Legacy per-ROI products to purge (replaced by the combined panel figure).
LEGACY_FIGURE_NAMES = [f"gust_label_map_roi{i}.png" for i in (1, 2, 3)]


# ---------------------------------------------------------------------------
# Dual-location helpers
# ---------------------------------------------------------------------------
def ensure_dirs() -> None:
    for d in (AGG_TBL_DIR, AGG_FIG_DIR, STAGE_TBL_DIR, STAGE_FIG_DIR):
        d.mkdir(parents=True, exist_ok=True)


def purge() -> None:
    for name in TABLE_NAMES:
        for d in (STAGE_TBL_DIR, AGG_TBL_DIR):
            p = d / name
            if p.exists():
                p.unlink()
                print(f"removed stale: {p}")
    for name in FIGURE_NAMES + LEGACY_FIGURE_NAMES:
        for d in (STAGE_FIG_DIR, AGG_FIG_DIR):
            p = d / name
            if p.exists():
                p.unlink()
                print(f"removed stale: {p}")


def save_table(df: pd.DataFrame, name: str) -> None:
    stage = STAGE_TBL_DIR / name
    df.to_csv(stage, index=False)
    shutil.copyfile(stage, AGG_TBL_DIR / name)
    print(f"saved: {stage}  ->  mirror: {AGG_TBL_DIR / name}")


def save_figure(fig, name: str, *, tight: bool = True) -> None:
    stage = STAGE_FIG_DIR / name
    fig.savefig(stage, dpi=300, bbox_inches="tight" if tight else None)
    plt.close(fig)
    shutil.copyfile(stage, AGG_FIG_DIR / name)
    print(f"saved: {stage}  ->  mirror: {AGG_FIG_DIR / name}")


# ---------------------------------------------------------------------------
# 1. KNMI scenario wind / gust factors
# ---------------------------------------------------------------------------
_SCEN_HDR = re.compile(r"^Scenario:\s+(\S+)\s*$")
_MET_LINE = re.compile(
    r"Met wind\s*:\s*DD=(\d+)\D+FF=([\d.]+)\s*m/s\D+FX=([\d.]+)\s*m/s\D+G=([\d.]+)"
)


def parse_scenario_summary(path: Path) -> dict[str, dict]:
    blocks: dict[str, dict] = {}
    current = None
    for line in path.read_text().splitlines():
        m = _SCEN_HDR.match(line)
        if m:
            current = m.group(1)
            blocks[current] = {}
            continue
        if current is None:
            continue
        mm = _MET_LINE.search(line)
        if mm:
            blocks[current].update(
                DD=int(mm.group(1)),
                FF=float(mm.group(2)),
                FX=float(mm.group(3)),
                G=float(mm.group(4)),
            )
    return blocks


def build_scenario_table(summary_path: Path, stats_path: Path) -> pd.DataFrame:
    blocks = parse_scenario_summary(summary_path)
    stats = json.loads(stats_path.read_text())
    rows = []
    for scen_id, direction_deg, source_key in SCENARIO_DEFS:
        if source_key not in blocks:
            raise KeyError(f"Scenario {source_key} not found in {summary_path}")
        b = blocks[source_key]
        phase = stats.get("scenario_phases", {}).get(source_key, {})
        rows.append(
            {
                "scenario_id": scen_id,
                "direction_deg": direction_deg,
                "source_key": source_key,
                "U_mean": b["FF"],
                "U_gust": b["FX"],
                "G": b["G"],
                "U_ref_mean_cfd": U_REF_MEAN,
                "extrapolated": scen_id == "S4",
                "phase_time": phase.get("time", ""),
                "source_file": str(summary_path),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 2. Gust long table (per tree x scenario)
# ---------------------------------------------------------------------------
def build_gust_long(exposure: pd.DataFrame, cws: pd.DataFrame, scen: pd.DataFrame) -> pd.DataFrame:
    valid_cws = cws.loc[
        cws["valid_cws"].astype(bool)
        & cws["filter_reason"].eq("valid")
        & cws["CWS_min"].notna()
    ][["roi_id", "tree_id", "CWS_min"]].copy()

    dir_to_scen = {r.direction_deg: r.scenario_id for r in scen.itertuples()}
    g_by = {r.scenario_id: r.G for r in scen.itertuples()}
    umean_by = {r.scenario_id: r.U_mean for r in scen.itertuples()}
    ugust_by = {r.scenario_id: r.U_gust for r in scen.itertuples()}

    exp = exposure[exposure["valid_cfd_sample"].astype(bool)].copy()
    exp["scenario_id"] = exp["direction_deg"].map(dir_to_scen)
    exp = exp.dropna(subset=["scenario_id"])
    exp["G"] = exp["scenario_id"].map(g_by)
    exp["U_mean_knmi"] = exp["scenario_id"].map(umean_by)
    exp["U_gust_knmi"] = exp["scenario_id"].map(ugust_by)

    df = exp.merge(valid_cws, on=["roi_id", "tree_id"], how="inner")
    df["U_ref_mean"] = U_REF_MEAN
    df["U_h_mean"] = df["A_i_theta"] * U_REF_MEAN
    df["U_h_gust"] = df["A_i_theta"] * U_REF_MEAN * df["G"]
    df["eta_mean"] = df["U_h_mean"] / df["CWS_min"]
    df["eta_gust"] = df["U_h_gust"] / df["CWS_min"]
    df["SM_gust"] = df["CWS_min"] - df["U_h_gust"]
    df["loaded_gust"] = df["eta_gust"] >= ETA_LOADED
    df["exceed_gust"] = df["eta_gust"] >= ETA_EXCEED

    keep = [
        "roi_id",
        "tree_id",
        "scenario_id",
        "direction_deg",
        "U_ref_mean",
        "A_i_theta",
        "G",
        "U_mean_knmi",
        "U_gust_knmi",
        "U_h_mean",
        "U_h_gust",
        "CWS_min",
        "eta_mean",
        "eta_gust",
        "SM_gust",
        "loaded_gust",
        "exceed_gust",
    ]
    return df[keep].sort_values(["roi_id", "tree_id", "scenario_id"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# 3. Per-tree summary + unified label
# ---------------------------------------------------------------------------
def build_gust_summary(
    long_df: pd.DataFrame, mean_long: pd.DataFrame, summary_stage1: pd.DataFrame
) -> tuple[pd.DataFrame, int]:
    # n_loaded_mean recomputed from Step 5 long for the consistency check.
    n_loaded_recalc = (
        mean_long.assign(_l=(mean_long["eta"] >= ETA_LOADED).astype(int))
        .groupby(["roi_id", "tree_id"], as_index=False)["_l"]
        .sum()
        .rename(columns={"_l": "n_loaded_mean_recalc"})
    )

    gust_agg = long_df.groupby(["roi_id", "tree_id"], as_index=False).agg(
        eta_max_gust=("eta_gust", "max"),
        SM_min_gust=("SM_gust", "min"),
        n_loaded_gust=("loaded_gust", "sum"),
        n_exceed_gust=("exceed_gust", "sum"),
        n_scen_gust=("scenario_id", "nunique"),
    )

    base = summary_stage1[
        [
            "roi_id",
            "tree_id",
            "functional_type",
            "tree_ht",
            "dbh",
            "x",
            "y",
            "CWS_min",
            "eta_max_mean",
            "n_loaded_mean",
            "n_exceed_mean",
            "aggregation_valid",
        ]
    ].copy()

    df = base.merge(gust_agg, on=["roi_id", "tree_id"], how="inner").merge(
        n_loaded_recalc, on=["roi_id", "tree_id"], how="left"
    )
    df["n_loaded_gust"] = df["n_loaded_gust"].astype(int)
    df["n_exceed_gust"] = df["n_exceed_gust"].astype(int)

    # Consistency: Step 5 summary n_loaded_mean vs recompute from Step 5 long.
    mism = int(
        (df["n_loaded_mean"].fillna(-1) != df["n_loaded_mean_recalc"].fillna(-1)).sum()
    )

    def unified(row) -> str:
        n = row["n_loaded_mean"]
        if n >= 2:
            return "Omnidirectionally-loaded"
        if n == 1:
            return "Directionally-loaded"
        if pd.notna(row["eta_max_gust"]) and row["eta_max_gust"] >= ETA_LOADED:
            return "Gust-sensitive"
        return "Robust-low"

    df["unified_label"] = df.apply(unified, axis=1)
    df["gust_added_loaded"] = (df["n_loaded_mean"] == 0) & (
        df["eta_max_gust"] >= ETA_LOADED
    )
    df["loaded_cat"] = df["n_loaded_mean"].map(common.loaded_key)

    cols = [
        "roi_id",
        "tree_id",
        "functional_type",
        "tree_ht",
        "dbh",
        "x",
        "y",
        "CWS_min",
        "eta_max_mean",
        "n_loaded_mean",
        "n_exceed_mean",
        "eta_max_gust",
        "SM_min_gust",
        "n_loaded_gust",
        "n_exceed_gust",
        "gust_added_loaded",
        "unified_label",
        "loaded_cat",
        "aggregation_valid",
    ]
    return df[cols].sort_values(["roi_id", "tree_id"]).reset_index(drop=True), mism


# ---------------------------------------------------------------------------
# 4. Transition matrix + ROI counts
# ---------------------------------------------------------------------------
def build_transition(summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    # (a) mean-wind loaded-count category -> unified_label
    for src in LOADED_CAT_ORDER:
        sub = summary[summary["loaded_cat"].eq(src)]
        total = len(sub)
        for dst in UNIFIED_LABELS:
            n = int((sub["unified_label"] == dst).sum())
            rows.append(
                {
                    "transition_type": "loaded_count_to_unified_label",
                    "from": src,
                    "to": dst,
                    "n": n,
                    "n_total_from": total,
                    "share": (n / total) if total else 0.0,
                }
            )
    # (b) gust_added_loaded -> unified_label
    for src in (False, True):
        sub = summary[summary["gust_added_loaded"].eq(src)]
        total = len(sub)
        for dst in UNIFIED_LABELS:
            n = int((sub["unified_label"] == dst).sum())
            rows.append(
                {
                    "transition_type": "gust_added_loaded_to_unified_label",
                    "from": str(src),
                    "to": dst,
                    "n": n,
                    "n_total_from": total,
                    "share": (n / total) if total else 0.0,
                }
            )
    return pd.DataFrame(rows)


def build_roi_counts(summary: pd.DataFrame) -> pd.DataFrame:
    rois = common.sort_rois(summary["roi_id"].unique())
    rows = []
    for roi in rois:
        sub = summary[summary["roi_id"].eq(roi)]
        rec = {"roi_id": roi, "n_trees": len(sub)}
        for lab in UNIFIED_LABELS:
            rec[lab] = int((sub["unified_label"] == lab).sum())
        for k in (0, 1, 2, 3):
            rec[f"n_loaded_mean_{k}"] = int((sub["n_loaded_mean"] == k).sum())
        for k in (0, 1, 2, 3):
            rec[f"n_loaded_gust_{k}"] = int((sub["n_loaded_gust"] == k).sum())
        rec["gust_added_loaded"] = int(sub["gust_added_loaded"].sum())
        rows.append(rec)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 5. Figures
# ---------------------------------------------------------------------------
def plot_transition_matrix(summary: pd.DataFrame, name: str) -> None:
    mat = np.zeros((len(LOADED_CAT_ORDER), len(UNIFIED_LABELS)), dtype=int)
    for i, src in enumerate(LOADED_CAT_ORDER):
        sub = summary[summary["loaded_cat"].eq(src)]
        for j, dst in enumerate(UNIFIED_LABELS):
            mat[i, j] = int((sub["unified_label"] == dst).sum())
    row_tot = mat.sum(axis=1, keepdims=True)
    shares = np.divide(mat, row_tot, out=np.zeros_like(mat, dtype=float), where=row_tot > 0)

    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    im = ax.imshow(shares, cmap="Purples", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(UNIFIED_LABELS)))
    ax.set_xticklabels(UNIFIED_LABELS, rotation=20, ha="right")
    ax.set_yticks(range(len(LOADED_CAT_ORDER)))
    ax.set_yticklabels([LOADED_CAT_LABEL[s] for s in LOADED_CAT_ORDER])
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            share = shares[i, j]
            txt = f"{mat[i, j]}\n({share * 100:.0f}%)" if row_tot[i, 0] > 0 else "0"
            ax.text(
                j, i, txt, ha="center", va="center", fontsize=9,
                color="white" if share > 0.55 else "black",
            )
    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cbar.set_label("Row share")
    ax.set_title("Mean-wind loaded-count category -> unified directional-and-gust label")
    fig.tight_layout()
    save_figure(fig, name)


def plot_roi_counts(counts: pd.DataFrame, name: str) -> None:
    rois = counts["roi_id"].tolist()
    y = np.arange(len(rois))
    height = 0.18
    max_count = counts[UNIFIED_LABELS].to_numpy().max()
    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    for k, lab in enumerate(UNIFIED_LABELS):
        bars = ax.barh(
            y + (k - 1.5) * height,
            counts[lab].to_numpy(),
            height=height,
            color=UNIFIED_COLORS[lab],
            edgecolor="black",
            linewidth=0.4,
            label=lab,
        )
        for bar, val in zip(bars, counts[lab].to_numpy()):
            if val > 0:
                ax.text(
                    bar.get_width() + max_count * 0.01,
                    bar.get_y() + bar.get_height() / 2,
                    f"{int(val)}",
                    ha="left",
                    va="center",
                    fontsize=7.5,
                )
    ax.set_yticks(y)
    ax.set_yticklabels([common.roi_pretty(r) for r in rois])
    ax.set_xlabel("Number of trees")
    ax.set_xlim(0, max_count * 1.12)
    ax.invert_yaxis()
    ax.set_title("Unified directional-and-gust label counts per ROI")
    ax.grid(axis="x", color="#dddddd", linewidth=0.6)
    ax.legend(loc="lower right", fontsize=8, frameon=True)
    fig.tight_layout()
    save_figure(fig, name)


def plot_label_maps_combined(summary: pd.DataFrame, rois: list[str], name: str) -> None:
    """All ROIs in one figure: equal-height panels, single bottom legend,
    combined right-hand statistics panel (no per-ROI duplicate images)."""
    sizes = {
        "Omnidirectionally-loaded": 80,
        "Directionally-loaded": 50,
        "Gust-sensitive": 50,
        "Robust-low": 14,
    }
    lws = {
        "Omnidirectionally-loaded": 0.6,
        "Directionally-loaded": 0.45,
        "Gust-sensitive": 0.45,
        "Robust-low": 0.15,
    }
    zo = {
        "Robust-low": 10,
        "Gust-sensitive": 16,
        "Directionally-loaded": 18,
        "Omnidirectionally-loaded": 22,
    }
    pad = 45
    buildings_by_roi = {r: common.read_buildings(r) for r in rois}
    aspects = [
        common.extent_aspect(buildings_by_roi[r].total_bounds, pad=pad) for r in rois
    ]
    fig, axes, sax = common.make_roi_grid(rois, aspects)
    entries = []
    for i, roi_id in enumerate(rois):
        ax = axes[roi_id]
        sub = summary[summary["roi_id"].eq(roi_id)].copy()
        b = list(buildings_by_roi[roi_id].total_bounds)
        pb = [b[0] - pad, b[1] - pad, b[2] + pad, b[3] + pad]
        buildings_by_roi[roi_id].plot(
            ax=ax, facecolor=common.BUILDING_FACE, edgecolor=common.BUILDING_EDGE,
            linewidth=0.3, alpha=0.95, zorder=2,
        )
        for lab in UNIFIED_LABELS:
            sel = sub[sub["unified_label"].eq(lab)]
            if sel.empty:
                continue
            ax.scatter(
                sel["x"], sel["y"], s=sizes[lab], c=UNIFIED_COLORS[lab],
                edgecolors="black", linewidths=lws[lab], alpha=0.95,
                label=lab, zorder=zo[lab],
            )
        ax.set_xlim(pb[0], pb[2])
        ax.set_ylim(pb[1], pb[3])
        ax.set_aspect("equal", adjustable="box")
        common.add_north_arrow(ax)
        common.add_scale_bar(ax)
        common.style_map_axis(ax, show_ylabel=(i == 0))
        roi_num = roi_id.replace("roi", "")
        ax.set_title(f"ROI {roi_num}", fontsize=12)
        counts = sub["unified_label"].value_counts()
        entries.append(
            (
                f"ROI {roi_num}",
                f"Trees   {len(sub)}\n"
                + "\n".join(
                    f"{lab[:14]:14s} {int(counts.get(lab, 0))}"
                    for lab in UNIFIED_LABELS
                ),
            )
        )
    fig.suptitle(
        r"Unified directional-and-gust label across ROIs"
        rf"  ($\eta_{{loaded}} \geq {ETA_LOADED:.2f}$; "
        r"$G_{S1}=1.545$, $G_{S3}=G_{S4}=1.4$)",
        fontsize=13,
        fontweight="semibold",
    )
    common.render_stats_panel(sax, "Per-ROI unified label", entries)
    handles = [
        mpatches.Patch(facecolor=UNIFIED_COLORS[lab], edgecolor="black", label=lab)
        for lab in UNIFIED_LABELS
    ]
    common.legend_bottom(fig, handles, title="Unified label")
    save_figure(fig, name, tight=False)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    ensure_dirs()
    purge()

    exposure = pd.read_csv(TABLES_DIR / "tree_directional_exposure.csv")
    cws = pd.read_csv(TABLES_DIR / "tree_cws_2H.csv")
    mean_long = pd.read_csv(TABLES_DIR / "tree_risk_meanwind_long.csv")
    summary_stage1 = pd.read_csv(TABLES_DIR / "tree_risk_meanwind_summary.csv")
    summary_stage1 = summary_stage1[summary_stage1["aggregation_valid"].astype(bool)].copy()

    # 1. Scenario wind / gust table
    scen = build_scenario_table(KNMI_SUMMARY, KNMI_STATS)
    save_table(scen, "scenario_wind_gust_factors.csv")
    print("\n=== Scenario wind / gust factors ===")
    print(f"source: {KNMI_SUMMARY}")
    for _, r in scen.iterrows():
        note = "  (extrapolated from S3)" if r["extrapolated"] else ""
        print(
            f"  {r['scenario_id']} DD={r['direction_deg']}: "
            f"U_mean={r['U_mean']:.1f} m/s, U_gust={r['U_gust']:.1f} m/s, "
            f"G={r['G']:.3f}{note}"
        )

    # 2. Gust long table
    long_df = build_gust_long(exposure, cws, scen)
    save_table(long_df, "tree_risk_gust_long.csv")
    print(f"\n=== tree_risk_gust_long: {len(long_df):,} rows (ROI x scenario) ===")
    print(
        long_df.groupby(["roi_id", "scenario_id"]).size().rename("n_rows").reset_index().to_string(index=False)
    )

    # 3. Summary + unified label
    summary, mism = build_gust_summary(long_df, mean_long, summary_stage1)
    save_table(summary, "tree_risk_gust_summary.csv")
    print(f"\n=== tree_risk_gust_summary: {len(summary):,} trees ===")
    print(
        f"n_loaded_mean consistency (Step5 summary vs recompute from Step5 long): "
        f"{'OK (0 mismatches)' if mism == 0 else f'WARNING {mism} mismatches'}"
    )

    print("\n=== n_loaded_mean distribution per ROI (0/1/2/3) ===")
    print(
        summary.groupby(["roi_id", "n_loaded_mean"]).size().unstack(fill_value=0)
        .reindex(columns=[0, 1, 2, 3], fill_value=0).to_string()
    )
    print("\n=== n_loaded_gust distribution per ROI (0/1/2/3) ===")
    print(
        summary.groupby(["roi_id", "n_loaded_gust"]).size().unstack(fill_value=0)
        .reindex(columns=[0, 1, 2, 3], fill_value=0).to_string()
    )
    print("\n=== Unified label counts per ROI ===")
    lab_counts = summary.groupby(["roi_id", "unified_label"]).size().unstack(fill_value=0)
    for lab in UNIFIED_LABELS:
        if lab not in lab_counts.columns:
            lab_counts[lab] = 0
    print(lab_counts[UNIFIED_LABELS].to_string())

    # eta_max_gust >= eta_max_mean sanity (G_s >= 1.4 > 1 => must be 100%)
    ge = int((summary["eta_max_gust"] >= summary["eta_max_mean"] - 1e-9).sum())
    total = len(summary)
    print(f"\n=== eta_max_gust >= eta_max_mean: {ge}/{total} ({ge / total * 100:.2f}%) ===")
    if ge != total:
        bad = summary[summary["eta_max_gust"] < summary["eta_max_mean"] - 1e-9]
        print("  ANOMALOUS rows:")
        print(bad[["roi_id", "tree_id", "eta_max_mean", "eta_max_gust"]].head(20).to_string(index=False))

    # 4. Transition matrix + ROI counts
    trans = build_transition(summary)
    save_table(trans, "gust_transition_matrix.csv")
    print("\n=== gust_transition_matrix.csv ===")
    print(trans.to_string(index=False))

    roi_counts = build_roi_counts(summary)
    save_table(roi_counts, "gust_sensitive_counts_by_roi.csv")
    print("\n=== gust_sensitive_counts_by_roi.csv ===")
    print(roi_counts.to_string(index=False))

    # 5. Figures
    plot_transition_matrix(summary, "gust_transition_matrix.png")
    plot_roi_counts(roi_counts, "gust_sensitive_counts_by_roi.png")
    plot_label_maps_combined(
        summary,
        common.sort_rois(summary["roi_id"].unique()),
        "gust_label_map_all_rois.png",
    )

    # 6. Dual-location existence / consistency check
    print("\n=== Dual-location output check ===")
    ok = True
    for name in TABLE_NAMES:
        s, a = STAGE_TBL_DIR / name, AGG_TBL_DIR / name
        good = s.exists() and a.exists()
        same = good and s.read_bytes() == a.read_bytes()
        ns = (sum(1 for _ in s.open()) - 1) if s.exists() else -1
        na = (sum(1 for _ in a.open()) - 1) if a.exists() else -1
        ok &= good and same and ns == na
        print(f"  {name}: stage={s.exists()} agg={a.exists()} rows={ns}/{na} byte-identical={same}")
    for name in FIGURE_NAMES:
        s, a = STAGE_FIG_DIR / name, AGG_FIG_DIR / name
        good = s.exists() and a.exists() and s.stat().st_size > 0 and a.stat().st_size > 0
        same = good and s.read_bytes() == a.read_bytes()
        ok &= good and same
        print(f"  {name}: stage={s.exists()} agg={a.exists()} nonzero&identical={good and same}")
    print(f"\nAll Step 7 outputs dual-located & consistent: {ok}")


if __name__ == "__main__":
    main()
