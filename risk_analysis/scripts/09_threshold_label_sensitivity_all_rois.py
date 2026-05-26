#!/usr/bin/env python3
"""Step 9 - All-ROI threshold sensitivity of the directional-and-gust 4-class label.

Tests how the final management-relevant label (the same taxonomy produced by
Step 7) responds to perturbing the loading threshold t in {0.65, 0.70, 0.75,
0.80}. The threshold acts simultaneously on

    n_loaded_mean_t = count_theta(eta_mean_theta >= t)
    eta_max_gust_t  = max_theta(eta_gust_theta)            [>= t for gust class]

Final label rule at threshold t:
    n_loaded_mean_t >= 2 -> Omnidirectionally-loaded
    n_loaded_mean_t == 1 -> Directionally-loaded
    eta_max_gust   >= t  -> Gust-sensitive
    otherwise            -> Robust-low

The main threshold is t = 0.70; transition matrices and Jaccard overlap are
computed relative to that anchor.

Inputs:
    tables/tree_risk_meanwind_long.csv  (roi_id, tree_id, direction_deg, eta)
    tables/tree_risk_gust_long.csv      (roi_id, tree_id, direction_deg, eta_gust)
    tables/tree_risk_gust_summary.csv   (roi_id, tree_id, x, y, unified_label)

Outputs:
    tables/threshold_label_sensitivity_summary_all_rois.csv
    tables/threshold_label_transition_vs_main_all_rois.csv
    tables/threshold_actionable_overlap_all_rois.csv
    tables/tree_label_threshold_sensitivity_all_rois.csv
    figures/threshold_label_counts_all_rois.png
    figures/threshold_actionable_overlap_all_rois.png
    figures/threshold_label_transition_heatmap_all_rois.png
    figures/threshold_sensitive_label_map_roi{1,2,3}.png
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path("/Volumes/Elements/thesis_data")
TABLES_DIR = PROJECT_ROOT / "risk_analysis" / "tables"
FIGURES_DIR = PROJECT_ROOT / "risk_analysis" / "figures"

COMMON_PATH = Path(__file__).with_name("04_common.py")
spec = importlib.util.spec_from_file_location("step6_common", COMMON_PATH)
common = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(common)

DIRECTIONS = [220, 260, 300]
THRESHOLDS = [0.65, 0.70, 0.75, 0.80]
T_MAIN = 0.70

LABEL_ORDER = [
    "Omnidirectionally-loaded",
    "Directionally-loaded",
    "Gust-sensitive",
    "Robust-low",
]
LABEL_COLORS = {
    "Omnidirectionally-loaded": "#a50f15",
    "Directionally-loaded": "#fd8d3c",
    "Gust-sensitive": "#7E57C2",
    "Robust-low": "#bdbdbd",
}


def t_tag(t: float) -> str:
    """Format threshold as suffix like 't65'."""
    return f"t{int(round(t * 100))}"


def classify(n_loaded: float, eta_max_gust: float, t: float) -> str:
    if pd.isna(n_loaded) or pd.isna(eta_max_gust):
        return "NA"
    if n_loaded >= 2:
        return "Omnidirectionally-loaded"
    if n_loaded == 1:
        return "Directionally-loaded"
    if eta_max_gust >= t:
        return "Gust-sensitive"
    return "Robust-low"


# ---------------------------------------------------------------------------
# Build tree-level wide table
# ---------------------------------------------------------------------------
def build_wide_etas(mean_long: pd.DataFrame, gust_long: pd.DataFrame) -> pd.DataFrame:
    mean_wide = (
        mean_long.pivot_table(
            index=["roi_id", "tree_id"],
            columns="direction_deg",
            values="eta",
            aggfunc="first",
        )
        .rename(columns={d: f"eta_mean_{d}" for d in DIRECTIONS})
        .reset_index()
    )
    gust_wide = (
        gust_long.pivot_table(
            index=["roi_id", "tree_id"],
            columns="direction_deg",
            values="eta_gust",
            aggfunc="first",
        )
        .rename(columns={d: f"eta_gust_{d}" for d in DIRECTIONS})
        .reset_index()
    )
    df = mean_wide.merge(gust_wide, on=["roi_id", "tree_id"], how="inner")

    mean_cols = [f"eta_mean_{d}" for d in DIRECTIONS]
    gust_cols = [f"eta_gust_{d}" for d in DIRECTIONS]
    finite = df[mean_cols + gust_cols].apply(np.isfinite).all(axis=1)
    n_drop = int((~finite).sum())
    if n_drop:
        print(f"  dropping {n_drop} rows with non-finite eta entries")
    df = df.loc[finite].reset_index(drop=True)

    df["eta_max_gust"] = df[gust_cols].max(axis=1)
    return df


def assign_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Add n_loaded_mean_t and label_t columns for each threshold t."""
    mean_cols = [f"eta_mean_{d}" for d in DIRECTIONS]
    eta_mean_arr = df[mean_cols].to_numpy()
    eta_max_gust = df["eta_max_gust"].to_numpy()
    for t in THRESHOLDS:
        tag = t_tag(t)
        n_loaded = (eta_mean_arr >= t).sum(axis=1)
        df[f"n_loaded_mean_{tag}"] = n_loaded
        labels = np.where(
            n_loaded >= 2,
            "Omnidirectionally-loaded",
            np.where(
                n_loaded == 1,
                "Directionally-loaded",
                np.where(
                    eta_max_gust >= t,
                    "Gust-sensitive",
                    "Robust-low",
                ),
            ),
        )
        df[f"label_{tag}"] = labels
    return df


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------
def summary_long(df: pd.DataFrame) -> pd.DataFrame:
    n_total = len(df)
    rows = []
    for t in THRESHOLDS:
        col = f"label_{t_tag(t)}"
        counts = df[col].value_counts().reindex(LABEL_ORDER, fill_value=0)
        for lab in LABEL_ORDER:
            n = int(counts[lab])
            rows.append(
                {
                    "threshold": t,
                    "label": lab,
                    "count": n,
                    "proportion": n / n_total if n_total else np.nan,
                }
            )
    return pd.DataFrame(rows)


def transition_table(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (from_label, to_label, test_threshold)."""
    main = df[f"label_{t_tag(T_MAIN)}"]
    rows = []
    for t in THRESHOLDS:
        if t == T_MAIN:
            continue
        test = df[f"label_{t_tag(t)}"]
        for from_lab in LABEL_ORDER:
            n_from = int((main == from_lab).sum())
            for to_lab in LABEL_ORDER:
                n = int(((main == from_lab) & (test == to_lab)).sum())
                rows.append(
                    {
                        "test_threshold": t,
                        "from_label_t70": from_lab,
                        "to_label_test": to_lab,
                        "n": n,
                        "n_from": n_from,
                        "row_share": (n / n_from) if n_from else np.nan,
                    }
                )
    return pd.DataFrame(rows)


def actionable_overlap_table(df: pd.DataFrame) -> pd.DataFrame:
    main_set = set(
        df.loc[df[f"label_{t_tag(T_MAIN)}"] != "Robust-low", ["roi_id", "tree_id"]]
        .itertuples(index=False, name=None)
    )
    rows = []
    for t in THRESHOLDS:
        s = set(
            df.loc[df[f"label_{t_tag(t)}"] != "Robust-low", ["roi_id", "tree_id"]]
            .itertuples(index=False, name=None)
        )
        inter = len(s & main_set)
        union = len(s | main_set)
        jacc = inter / union if union else np.nan
        rows.append(
            {
                "threshold": t,
                "n_actionable": len(s),
                "n_actionable_t70": len(main_set),
                "n_intersection_with_t70": inter,
                "n_union_with_t70": union,
                "jaccard_actionable": jacc,
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def plot_label_counts(df: pd.DataFrame, out: Path) -> None:
    counts = {}
    for t in THRESHOLDS:
        col = f"label_{t_tag(t)}"
        counts[t] = df[col].value_counts().reindex(LABEL_ORDER, fill_value=0)
    cnt = pd.DataFrame(counts).T[LABEL_ORDER]

    fig, ax = plt.subplots(figsize=(8.2, 5.4))
    x = np.arange(len(THRESHOLDS))
    bottom = np.zeros(len(THRESHOLDS))
    for lab in LABEL_ORDER:
        vals = cnt[lab].to_numpy()
        ax.bar(
            x, vals, bottom=bottom,
            color=LABEL_COLORS[lab], label=lab, edgecolor="white",
        )
        for i, (v, b) in enumerate(zip(vals, bottom)):
            if v > 0:
                ax.text(
                    x[i], b + v / 2, f"{int(v)}",
                    ha="center", va="center", fontsize=8,
                    color="black" if lab == "Robust-low" else "white",
                    fontweight="bold",
                )
        bottom += vals
    ax.set_xticks(x)
    ax.set_xticklabels([f"t={t:.2f}\n(n={int(cnt.iloc[i].sum())})"
                        for i, t in enumerate(THRESHOLDS)])
    ax.set_ylabel("Tree count (all 3 ROIs)")
    ax.set_title("Final directional-and-gust label counts vs threshold (all ROIs combined)")
    ax.legend(fontsize=8, loc="upper right", framealpha=0.95)
    fig.tight_layout()
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"saved: {out}")


def plot_actionable_overlap(overlap: pd.DataFrame, out: Path) -> None:
    fig, ax1 = plt.subplots(figsize=(7.2, 4.8))
    x = overlap["threshold"].to_numpy()

    bars = ax1.bar(
        x, overlap["n_actionable"], width=0.035,
        color="#4C72B0", alpha=0.75, label="actionable count",
    )
    for rect, v in zip(bars, overlap["n_actionable"]):
        ax1.text(rect.get_x() + rect.get_width() / 2,
                 rect.get_height() + 5, f"{int(v)}",
                 ha="center", va="bottom", fontsize=8)
    ax1.set_xlabel("Threshold t")
    ax1.set_ylabel("Actionable count (label != Robust-low)", color="#4C72B0")
    ax1.tick_params(axis="y", labelcolor="#4C72B0")
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{t:.2f}" for t in x])

    ax2 = ax1.twinx()
    ax2.plot(
        x, overlap["jaccard_actionable"], marker="o", color="#C44E52",
        lw=1.8, label="Jaccard vs t=0.70",
    )
    for xi, yi in zip(x, overlap["jaccard_actionable"]):
        ax2.text(xi, yi + 0.015, f"{yi:.3f}", ha="center", va="bottom",
                 fontsize=8, color="#C44E52")
    ax2.set_ylim(0, 1.05)
    ax2.set_ylabel("Jaccard overlap (vs t=0.70)", color="#C44E52")
    ax2.tick_params(axis="y", labelcolor="#C44E52")

    ax1.set_title("Actionable set sensitivity to threshold (all ROIs combined)")
    fig.tight_layout()
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"saved: {out}")


def plot_transition_heatmap(df: pd.DataFrame, out: Path) -> None:
    """Three row-normalised heatmaps: 0.70 -> {0.65, 0.75, 0.80}."""
    test_thresholds = [0.65, 0.75, 0.80]
    main_col = f"label_{t_tag(T_MAIN)}"
    n_total = len(df)

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 5.0), sharey=True)
    im = None
    for k, (ax, t) in enumerate(zip(axes, test_thresholds)):
        test_col = f"label_{t_tag(t)}"
        mat = np.zeros((len(LABEL_ORDER), len(LABEL_ORDER)), dtype=int)
        for i, cs in enumerate(LABEL_ORDER):
            for j, cd in enumerate(LABEL_ORDER):
                mat[i, j] = int(
                    (df[main_col].eq(cs) & df[test_col].eq(cd)).sum()
                )
        row_tot = mat.sum(axis=1, keepdims=True)
        share = np.divide(
            mat, row_tot, out=np.zeros_like(mat, dtype=float), where=row_tot > 0
        )
        im = ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
        for i in range(len(LABEL_ORDER)):
            for j in range(len(LABEL_ORDER)):
                txt = f"{mat[i, j]}\n({share[i, j] * 100:.0f}%)"
                color = "white" if share[i, j] > 0.55 else "black"
                ax.text(j, i, txt, ha="center", va="center", fontsize=8, color=color)
        ax.set_xticks(range(len(LABEL_ORDER)))
        ax.set_xticklabels(LABEL_ORDER, rotation=25, ha="right", fontsize=8)
        ax.set_yticks(range(len(LABEL_ORDER)))
        if k == 0:
            ax.set_yticklabels(LABEL_ORDER, fontsize=8)
            ax.set_ylabel("from label (t = 0.70)", fontsize=9)
        else:
            ax.tick_params(axis="y", which="both", left=False, labelleft=False)
        ax.set_xlabel(f"to label (t = {t:.2f})", fontsize=9)
        ax.set_title(f"0.70 -> {t:.2f}  (n={n_total})", fontsize=10)
    fig.suptitle(
        "Final-label transitions under threshold sensitivity (row-normalised)",
        fontsize=11.5,
    )
    fig.colorbar(im, ax=axes, shrink=0.7, label="row share")
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"saved: {out}")


def plot_roi_map(df: pd.DataFrame, roi_id: str, out: Path) -> None:
    try:
        buildings = common.read_buildings(roi_id)
    except Exception as exc:
        print(f"skip map {roi_id}: {exc}")
        return

    sub = df[df["roi_id"].eq(roi_id)].copy()
    if sub.empty:
        print(f"skip map {roi_id}: no trees")
        return

    main_col = f"label_{t_tag(T_MAIN)}"
    sub["shift_65"] = sub[f"label_{t_tag(0.65)}"].ne(sub[main_col])
    sub["shift_75"] = sub[f"label_{t_tag(0.75)}"].ne(sub[main_col])
    sub["shift_80"] = sub[f"label_{t_tag(0.80)}"].ne(sub[main_col])
    sub["any_shift"] = sub[["shift_65", "shift_75", "shift_80"]].any(axis=1)

    bounds = list(buildings.total_bounds)
    pad = 45
    pb = [bounds[0] - pad, bounds[1] - pad, bounds[2] + pad, bounds[3] + pad]

    fig, ax = plt.subplots(figsize=(9.0, 7.6))
    buildings.plot(
        ax=ax, facecolor="#e6e6e6", edgecolor="#404040",
        linewidth=0.25, zorder=2,
    )

    stable = sub[~sub["any_shift"]]
    ax.scatter(
        stable["x"], stable["y"], s=8, c="#BFBFBF", edgecolors="none",
        alpha=0.55, label=f"Stable label (n={len(stable)})", zorder=5,
    )

    cats = [
        ("only_65", sub["shift_65"] & ~sub["shift_75"] & ~sub["shift_80"], "#4C72B0",
         "Shift only at t=0.65 (relax)"),
        ("only_80", ~sub["shift_65"] & ~sub["shift_75"] & sub["shift_80"], "#C44E52",
         "Shift only at t=0.80 (tighten)"),
        ("only_75", ~sub["shift_65"] & sub["shift_75"] & ~sub["shift_80"], "#DD8452",
         "Shift only at t=0.75"),
        ("multi", (sub["shift_65"].astype(int) + sub["shift_75"].astype(int)
                   + sub["shift_80"].astype(int)) >= 2, "#8E44AD",
         "Shift at >=2 thresholds"),
    ]
    for _, mask, color, label in cats:
        s = sub[mask]
        if s.empty:
            continue
        ax.scatter(
            s["x"], s["y"], s=44, c=color, edgecolors="black",
            linewidths=0.5, alpha=0.95,
            label=f"{label} (n={len(s)})", zorder=15,
        )

    ax.set_xlim(pb[0], pb[2])
    ax.set_ylim(pb[1], pb[3])
    ax.set_aspect("equal", adjustable="box")
    common.style_map_axis(ax)
    common.add_north_arrow(ax)
    common.add_scale_bar(ax)
    ax.set_title(
        f"{common.roi_pretty(roi_id)} - trees whose final label shifts "
        f"between t=0.70 and {{0.65, 0.75, 0.80}}"
    )
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"saved: {out}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    mean_long = pd.read_csv(TABLES_DIR / "tree_risk_meanwind_long.csv")
    gust_long = pd.read_csv(TABLES_DIR / "tree_risk_gust_long.csv")
    gust_summary = pd.read_csv(TABLES_DIR / "tree_risk_gust_summary.csv")

    print(f"=== Inputs ===")
    print(f"  meanwind_long rows: {len(mean_long)}")
    print(f"  gust_long rows    : {len(gust_long)}")
    print(f"  gust_summary rows : {len(gust_summary)}")

    df = build_wide_etas(mean_long, gust_long)
    df = df.merge(
        gust_summary[["roi_id", "tree_id", "x", "y", "unified_label"]],
        on=["roi_id", "tree_id"],
        how="inner",
    )
    print(f"  joined trees (mean & gust & summary): {len(df)}")

    df = assign_labels(df)

    # --- Validation 1: t=0.70 must reproduce unified_label ----------------
    main_col = f"label_{t_tag(T_MAIN)}"
    mismatch = df[df[main_col] != df["unified_label"]]
    print("\n=== Validation: t=0.70 label vs Step-7 unified_label ===")
    print(f"  mismatched rows: {len(mismatch)}")
    if len(mismatch):
        print(mismatch[["roi_id", "tree_id", "unified_label", main_col]].head(10))
        raise SystemExit("t=0.70 labels diverge from Step-7 unified_label.")

    # --- Validation 2: monotonicity of n_loaded_mean ----------------------
    print("\n=== Aggregate n_loaded_mean per threshold (should be non-increasing) ===")
    prev = None
    for t in THRESHOLDS:
        s = df[f"n_loaded_mean_{t_tag(t)}"].sum()
        m = df[f"n_loaded_mean_{t_tag(t)}"].mean()
        flag = ""
        if prev is not None and s > prev:
            flag = "  !! INCREASED !!"
        print(f"  t={t:.2f}: sum={int(s)}, mean per tree={m:.4f}{flag}")
        prev = s

    # --- Build & write summary tables -------------------------------------
    summ = summary_long(df)
    summ_out = TABLES_DIR / "threshold_label_sensitivity_summary_all_rois.csv"
    summ.to_csv(summ_out, index=False)
    print(f"\nsaved: {summ_out}")
    print(summ.to_string(index=False))

    trans = transition_table(df)
    trans_out = TABLES_DIR / "threshold_label_transition_vs_main_all_rois.csv"
    trans.to_csv(trans_out, index=False)
    print(f"\nsaved: {trans_out}")

    overlap = actionable_overlap_table(df)
    overlap_out = TABLES_DIR / "threshold_actionable_overlap_all_rois.csv"
    overlap.to_csv(overlap_out, index=False)
    print(f"\nsaved: {overlap_out}")
    print(overlap.to_string(index=False))

    # --- Validation 3: actionable monotonicity & jaccard@0.70 = 1 ---------
    print("\n=== Validation: actionable monotonicity & jaccard@0.70 ===")
    n_act = overlap["n_actionable"].to_numpy()
    is_mono = np.all(np.diff(n_act) <= 0)
    print(f"  n_actionable non-increasing: {bool(is_mono)} -> {n_act.tolist()}")
    j70 = overlap.loc[overlap["threshold"].eq(T_MAIN), "jaccard_actionable"].iloc[0]
    print(f"  jaccard_actionable @ t=0.70: {j70:.6f} (must be 1.0)")
    assert abs(j70 - 1.0) < 1e-9, "jaccard@0.70 must equal 1.0"

    # --- Main label transitions print -------------------------------------
    print("\n=== Major label transitions vs t=0.70 ===")
    for t in (0.65, 0.75, 0.80):
        sub = trans[trans["test_threshold"].eq(t)]
        non_diag = sub[sub["from_label_t70"] != sub["to_label_test"]]
        non_diag = non_diag[non_diag["n"] > 0].sort_values("n", ascending=False)
        print(f"\n  t=0.70 -> t={t:.2f} (non-diagonal cells with count > 0):")
        if non_diag.empty:
            print("    (none — labels identical)")
        else:
            for _, row in non_diag.iterrows():
                print(f"    {row['from_label_t70']:>26s} -> "
                      f"{row['to_label_test']:<26s} n={int(row['n'])} "
                      f"({row['row_share'] * 100:.1f}% of from)")

    # --- Write tree-level wide table --------------------------------------
    keep = ["roi_id", "tree_id", "x", "y", "unified_label",
            "eta_mean_220", "eta_mean_260", "eta_mean_300",
            "eta_gust_220", "eta_gust_260", "eta_gust_300", "eta_max_gust"]
    for t in THRESHOLDS:
        keep.append(f"n_loaded_mean_{t_tag(t)}")
        keep.append(f"label_{t_tag(t)}")
    tree_out = TABLES_DIR / "tree_label_threshold_sensitivity_all_rois.csv"
    df[keep].to_csv(tree_out, index=False)
    print(f"\nsaved: {tree_out} ({len(df)} rows)")

    # --- Figures ----------------------------------------------------------
    plot_label_counts(df, FIGURES_DIR / "threshold_label_counts_all_rois.png")
    plot_actionable_overlap(
        overlap, FIGURES_DIR / "threshold_actionable_overlap_all_rois.png"
    )
    plot_transition_heatmap(
        df, FIGURES_DIR / "threshold_label_transition_heatmap_all_rois.png"
    )
    for roi in ("roi1", "roi2", "roi3"):
        plot_roi_map(
            df, roi, FIGURES_DIR / f"threshold_sensitive_label_map_{roi}.png"
        )

    # --- File existence ---------------------------------------------------
    print("\n=== Expected output files ===")
    expected = [
        TABLES_DIR / "threshold_label_sensitivity_summary_all_rois.csv",
        TABLES_DIR / "threshold_label_transition_vs_main_all_rois.csv",
        TABLES_DIR / "threshold_actionable_overlap_all_rois.csv",
        TABLES_DIR / "tree_label_threshold_sensitivity_all_rois.csv",
        FIGURES_DIR / "threshold_label_counts_all_rois.png",
        FIGURES_DIR / "threshold_actionable_overlap_all_rois.png",
        FIGURES_DIR / "threshold_label_transition_heatmap_all_rois.png",
        FIGURES_DIR / "threshold_sensitive_label_map_roi1.png",
        FIGURES_DIR / "threshold_sensitive_label_map_roi2.png",
        FIGURES_DIR / "threshold_sensitive_label_map_roi3.png",
    ]
    for p in expected:
        print(f"  {'OK' if p.exists() else 'MISSING'}  {p}")


if __name__ == "__main__":
    main()
