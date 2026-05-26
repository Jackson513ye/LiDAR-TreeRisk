#!/usr/bin/env python3
"""Step 6 — mean-wind CWS-ratio band count/proportion figures + cross-ROI CSVs.

Bands (Step 5 eta = U_h_mean / CWS_min):
  Below-loaded        eta < 0.70          grey   #bdbdbd
  Loaded-subcritical  0.70 <= eta < 1.0   orange #ff7f0e
  Exceeding-CWS       eta >= 1.0          red    #d62728

Stack order is fixed Below-loaded -> Loaded-subcritical -> Exceeding-CWS.

Outputs (dual-located: step06 stage archive + aggregate mirror):
  figures/ eta_band_counts_by_direction_all_rois.png
           eta_band_counts_by_roi_direction.png
           eta_band_max_counts_by_roi.png            (percentage composition)
  tables/  cross_roi_eta_band_by_direction.csv
           cross_roi_eta_band_max_summary.csv
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


COMMON_PATH = Path(__file__).with_name("04_common.py")
spec = importlib.util.spec_from_file_location("step6_common", COMMON_PATH)
common = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(common)


LONG_CSV = common.TABLES_DIR / "tree_risk_meanwind_long.csv"
SUMMARY_CSV = common.TABLES_DIR / "tree_risk_meanwind_summary.csv"

ETA_BANDS = ["Below-loaded", "Loaded-subcritical", "Exceeding-CWS"]  # stack order
BAND_COLORS = {
    "Below-loaded": "#bdbdbd",
    "Loaded-subcritical": "#ff7f0e",
    "Exceeding-CWS": "#d62728",
}
DIRECTIONS = [220, 260, 300]

FIGURES = [
    "eta_band_counts_by_direction_all_rois.png",
    "eta_band_counts_by_roi_direction.png",
    "eta_band_max_counts_by_roi.png",
]
TABLES = [
    "cross_roi_eta_band_by_direction.csv",
    "cross_roi_eta_band_max_summary.csv",
]
LEGACY_TABLES = ["cross_roi_scenario_label.csv"]


def _despine(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#e3e8eb", linewidth=0.7)
    ax.set_axisbelow(True)


def _band_legend(ax):
    handles = [
        mpatches.Patch(facecolor=BAND_COLORS[b], edgecolor="white", label=b)
        for b in ETA_BANDS
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.10),
              ncol=3, frameon=False, handletextpad=0.6, columnspacing=2.0)


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------
def build_by_direction(long: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (roi, dd), g in long.groupby(["roi_id", "direction_deg"]):
        n = len(g)
        c_below = int((g["eta_band"] == "Below-loaded").sum())
        c_load = int((g["eta_band"] == "Loaded-subcritical").sum())
        c_exc = int((g["eta_band"] == "Exceeding-CWS").sum())
        rows.append(
            {
                "roi_id": roi,
                "direction_deg": int(dd),
                "valid_tree_count": n,
                "count_below_loaded": c_below,
                "count_loaded_subcritical": c_load,
                "count_exceeding_cws": c_exc,
                "prop_below_loaded": c_below / n if n else np.nan,
                "prop_loaded_subcritical": c_load / n if n else np.nan,
                "prop_exceeding_cws": c_exc / n if n else np.nan,
                "prop_loaded_or_exceeding": (c_load + c_exc) / n if n else np.nan,
                "median_eta": g["eta"].median(),
                "p95_eta": g["eta"].quantile(0.95),
                "median_U_h_mean": g["U_h_mean"].median(),
                "median_CWS_min": g["CWS_min"].median(),
            }
        )
    return pd.DataFrame(rows).sort_values(["roi_id", "direction_deg"])


def build_max_summary(summary: pd.DataFrame) -> pd.DataFrame:
    agg = summary[summary["aggregation_valid"].eq(True)].copy()
    rows = []
    for roi, g in agg.groupby("roi_id"):
        n = len(g)
        c_below = int((g["eta_band_max_mean"] == "Below-loaded").sum())
        c_load = int((g["eta_band_max_mean"] == "Loaded-subcritical").sum())
        c_exc = int((g["eta_band_max_mean"] == "Exceeding-CWS").sum())
        dom = g["max_eta_direction_deg"].mode()
        rows.append(
            {
                "roi_id": roi,
                "valid_tree_count": n,
                "count_below_loaded_max": c_below,
                "count_loaded_subcritical_max": c_load,
                "count_exceeding_cws_max": c_exc,
                "prop_below_loaded_max": c_below / n if n else np.nan,
                "prop_loaded_subcritical_max": c_load / n if n else np.nan,
                "prop_exceeding_cws_max": c_exc / n if n else np.nan,
                "prop_loaded_or_exceeding_max": (c_load + c_exc) / n if n else np.nan,
                "median_eta_max_mean": g["eta_max_mean"].median(),
                "p95_eta_max_mean": g["eta_max_mean"].quantile(0.95),
                "median_CWS_min": g["CWS_min"].median(),
                "median_U_h_max_mean": g["U_h_max_mean"].median(),
                "dominant_max_eta_direction": int(dom.iloc[0])
                if not dom.empty
                else pd.NA,
            }
        )
    return pd.DataFrame(rows).sort_values("roi_id")


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def fig_counts_by_direction(long: pd.DataFrame) -> None:
    """Stacked band counts per direction, pooled over all ROIs."""
    mat = (
        long.groupby(["direction_deg", "eta_band"])
        .size()
        .unstack(fill_value=0)
        .reindex(index=DIRECTIONS, columns=ETA_BANDS, fill_value=0)
    )
    x = np.arange(len(DIRECTIONS))
    fig, ax = plt.subplots(figsize=(7.6, 5.4))
    bottom = np.zeros(len(DIRECTIONS))
    for band in ETA_BANDS:
        vals = mat[band].to_numpy()
        ax.bar(x, vals, 0.55, bottom=bottom, color=BAND_COLORS[band],
               edgecolor="white", linewidth=1.0, label=band)
        bottom += vals
    ymax = float(bottom.max())
    for xi in x:
        below = int(mat["Below-loaded"].iloc[xi])
        load = int(mat["Loaded-subcritical"].iloc[xi])
        exc = int(mat["Exceeding-CWS"].iloc[xi])
        ax.text(xi, below / 2, f"{below}", ha="center", va="center",
                fontsize=10, fontweight="semibold", color=common.INK)
        ax.text(xi, bottom[xi] + ymax * 0.012,
                f"Loaded {load} · Exceeding {exc}", ha="center", va="bottom",
                fontsize=8, color="#9a3b2e", fontweight="semibold")
    ax.set_xticks(x)
    ax.set_xticklabels([f"DD{d}" for d in DIRECTIONS])
    ax.set_ylim(0, ymax * 1.12)
    ax.set_ylabel("Number of trees")
    ax.set_title("Mean-wind CWS-ratio band counts by direction (all ROIs)")
    _despine(ax)
    _band_legend(ax)
    fig.tight_layout()
    common.save_figure(fig, "eta_band_counts_by_direction_all_rois.png")


def fig_counts_by_roi_direction(long: pd.DataFrame, rois: list[str]) -> None:
    """Per ROI: one stacked bar per direction (counts)."""
    x = np.arange(len(rois))
    grp_w = 0.74
    bw = grp_w / len(DIRECTIONS)
    fig, ax = plt.subplots(figsize=(9.4, 5.8))
    ymax = 0.0
    tick_pos, tick_lab = [], []
    for j, dd in enumerate(DIRECTIONS):
        sub = long[long["direction_deg"].eq(dd)]
        mat = (
            sub.groupby(["roi_id", "eta_band"])
            .size()
            .unstack(fill_value=0)
            .reindex(index=rois, columns=ETA_BANDS, fill_value=0)
        )
        xpos = x - grp_w / 2 + bw * (j + 0.5)
        bottom = np.zeros(len(rois))
        for band in ETA_BANDS:
            vals = mat[band].to_numpy()
            ax.bar(xpos, vals, bw * 0.92, bottom=bottom, color=BAND_COLORS[band],
                   edgecolor="white", linewidth=0.6,
                   label=band if j == 0 else None)
            bottom += vals
        ymax = max(ymax, float(bottom.max()))
        n_load_arr = (mat["Loaded-subcritical"] + mat["Exceeding-CWS"]).to_numpy()
        for xi, tot, n_load in zip(xpos, bottom, n_load_arr):
            ax.text(xi, tot + ymax * 0.012, f"+{int(n_load)}", ha="center",
                    va="bottom", fontsize=7.5, color="#9a3b2e",
                    fontweight="semibold")
        tick_pos.extend(xpos.tolist())
        tick_lab.extend([f"DD{dd}"] * len(rois))

    order = np.argsort(tick_pos)
    ax.set_xticks(np.array(tick_pos)[order])
    ax.set_xticklabels(np.array(tick_lab)[order], fontsize=7.8,
                       color=common.MUTED)
    ax.set_ylim(0, ymax * 1.10)
    # ROI group labels on a lower row.
    for i, r in enumerate(rois):
        ax.annotate(common.roi_pretty(r), xy=(x[i], 0), xytext=(0, -34),
                    textcoords="offset points", ha="center", va="top",
                    fontsize=11, fontweight="semibold", color=common.INK,
                    annotation_clip=False)
    ax.set_ylabel("Number of trees")
    ax.set_title("Mean-wind CWS-ratio band counts by ROI and direction\n"
                 r"(+n = Loaded-subcritical + Exceeding-CWS trees)",
                 fontsize=12)
    _despine(ax)
    handles = [
        mpatches.Patch(facecolor=BAND_COLORS[b], edgecolor="white", label=b)
        for b in ETA_BANDS
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 0.0), handletextpad=0.6, columnspacing=2.0)
    fig.subplots_adjust(bottom=0.20, top=0.86)
    common.save_figure(fig, "eta_band_counts_by_roi_direction.png", tight=False)


def fig_max_counts_by_roi(summary: pd.DataFrame, rois: list[str]) -> None:
    """Worst-case eta_band composition per ROI (percentage).

    Below-loaded dominates (~95-99%), so a single 100% stack hides the bands of
    interest. Left panel: full 100% composition. Right panel: zoom on the
    loaded-or-exceeding fraction only, so the small Loaded-subcritical /
    Exceeding-CWS shares are legible.
    """
    agg = summary[summary["aggregation_valid"].eq(True)]
    mat = (
        agg.groupby(["roi_id", "eta_band_max_mean"])
        .size()
        .unstack(fill_value=0)
        .reindex(index=rois, columns=ETA_BANDS, fill_value=0)
    )
    counts = mat.copy()
    prop = mat.div(mat.sum(axis=1), axis=0) * 100
    x = np.arange(len(rois))
    labels = [common.roi_pretty(r) for r in rois]

    fig, (axl, axr) = plt.subplots(1, 2, figsize=(11.4, 5.4))

    # Left: full 100% stacked composition.
    bottom = np.zeros(len(rois))
    for band in ETA_BANDS:
        vals = prop[band].to_numpy()
        axl.bar(x, vals, 0.55, bottom=bottom, color=BAND_COLORS[band],
                edgecolor="white", linewidth=1.0, label=band)
        for i, (v, base) in enumerate(zip(vals, bottom)):
            if v >= 8:
                axl.text(i, base + v / 2,
                         f"{v:.1f}%\n(n={int(counts.iloc[i][band])})",
                         ha="center", va="center", fontsize=8.5,
                         fontweight="semibold",
                         color="white" if band == "Exceeding-CWS" else common.INK)
        bottom += vals
    axl.set_xticks(x)
    axl.set_xticklabels(labels)
    axl.set_ylim(0, 105)
    axl.set_ylabel("Composition (% of valid trees)")
    axl.set_title("Full worst-case composition")
    _despine(axl)

    # Right: zoom on Loaded-subcritical + Exceeding-CWS only.
    zoom = ["Loaded-subcritical", "Exceeding-CWS"]
    bottom = np.zeros(len(rois))
    top = 0.0
    for band in zoom:
        vals = prop[band].to_numpy()
        top = max(top, float((bottom + vals).max()))
        axr.bar(x, vals, 0.55, bottom=bottom, color=BAND_COLORS[band],
                edgecolor="white", linewidth=1.0, label=band)
        for i, (v, base) in enumerate(zip(vals, bottom)):
            if v > 0:
                axr.text(i, base + v + 0.06,
                         f"{band.split('-')[0]} {v:.2f}% (n={int(counts.iloc[i][band])})",
                         ha="center", va="bottom", fontsize=7.8,
                         color=BAND_COLORS[band], fontweight="semibold")
        bottom += vals
    axr.set_xticks(x)
    axr.set_xticklabels(labels)
    axr.set_ylim(0, top * 1.45 + 0.4)
    axr.set_ylabel("Share of valid trees (%)")
    axr.set_title("Zoom: Loaded-subcritical + Exceeding-CWS")
    _despine(axr)

    handles = [
        mpatches.Patch(facecolor=BAND_COLORS[b], edgecolor="white", label=b)
        for b in ETA_BANDS
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, -0.02), handletextpad=0.6, columnspacing=2.0)
    fig.suptitle("Worst-case mean-wind CWS-ratio band composition by ROI",
                 fontsize=13, fontweight="semibold")
    fig.tight_layout(rect=(0, 0.05, 1, 0.96))
    common.save_figure(fig, "eta_band_max_counts_by_roi.png")


def main() -> None:
    common.ensure_dirs()
    common.purge(figure_names=FIGURES, table_names=TABLES + LEGACY_TABLES)

    long = pd.read_csv(LONG_CSV)
    summary = pd.read_csv(SUMMARY_CSV)
    rois = common.sort_rois(long["roi_id"].unique())

    by_dir = build_by_direction(long)
    max_sum = build_max_summary(summary)
    common.save_table(by_dir, "cross_roi_eta_band_by_direction.csv")
    common.save_table(max_sum, "cross_roi_eta_band_max_summary.csv")

    fig_counts_by_direction(long)
    fig_counts_by_roi_direction(long, rois)
    fig_max_counts_by_roi(summary, rois)

    print("=== Step 6 eta-band count/proportion figures + summary tables ===")
    print("\n--- cross_roi_eta_band_by_direction.csv ---")
    print(by_dir.to_string(index=False))
    print("\n--- cross_roi_eta_band_max_summary.csv ---")
    print(max_sum.to_string(index=False))
    print(f"\nGenerated figures: {FIGURES}")
    print(f"Generated tables: {TABLES}")


if __name__ == "__main__":
    main()
