#!/usr/bin/env python3
"""Step 6 — mean-wind CWS-ratio band maps (per-direction + worst-case).

Classification variable is Step 5's eta = U_h_mean / CWS_min binned into:

  Exceeding-CWS       eta >= 1.0          red    #d62728
  Loaded-subcritical  0.70 <= eta < 1.0   orange #ff7f0e
  Below-loaded        eta < 0.70          grey   #bdbdbd

All-ROI panel layout (reuses 04_common): three ROIs side by side at identical
panel height, the corresponding direction's CFD U_horiz contour as background
(0-20 m s-1, ticks 0/4/8/12/16/20, same method as exposure_A_map_DD*_all_rois),
one shared categorical legend below the maps and one combined right-hand
statistics panel (valid count + the three band counts per ROI). No per-ROI
duplicate images, no in-axes legend / stats box.

Outputs (dual-located: step06 stage archive + aggregate mirror):
  eta_band_map_DD220_all_rois.png
  eta_band_map_DD260_all_rois.png
  eta_band_map_DD300_all_rois.png
  eta_band_map_max_all_rois.png        (DD260 basemap, worst-case eta_band)
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd


COMMON_PATH = Path(__file__).with_name("04_common.py")
spec = importlib.util.spec_from_file_location("step6_common", COMMON_PATH)
common = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(common)


LONG_CSV = common.TABLES_DIR / "tree_risk_meanwind_long.csv"
SUMMARY_CSV = common.TABLES_DIR / "tree_risk_meanwind_summary.csv"

ETA_BANDS = ["Below-loaded", "Loaded-subcritical", "Exceeding-CWS"]
BAND_COLORS = {
    "Below-loaded": "#bdbdbd",
    "Loaded-subcritical": "#ff7f0e",
    "Exceeding-CWS": "#d62728",
}
BAND_LABEL = {
    "Below-loaded": r"Below-loaded ($\eta<0.70$)",
    "Loaded-subcritical": r"Loaded-subcritical ($0.70\leq\eta<1.0$)",
    "Exceeding-CWS": r"Exceeding-CWS ($\eta\geq1.0$)",
}
POINT_STYLE = {
    "Below-loaded": dict(s=14, lw=0.15, zorder=20),
    "Loaded-subcritical": dict(s=48, lw=0.45, zorder=24),
    "Exceeding-CWS": dict(s=95, lw=0.6, zorder=28),
}

WIND_VMAX = 20.0
WIND_TICKS = [0, 4, 8, 12, 16, 20]
BUILD_PAD = 45
DIRECTIONS = [220, 260, 300]
BASEMAP_DIRECTION = 260

LEGACY_FIGURES = (
    [f"risk_map_meanwind_roi{i}.png" for i in (1, 2, 3)]
    + ["risk_map_meanwind_all_rois.png", "risk_class_proportion_stacked.png"]
    + [f"scenario_label_map_roi{i}.png" for i in (1, 2, 3)]
    + ["scenario_label_map_all_rois.png"]
)
NEW_FIGURES = [f"eta_band_map_DD{d}_all_rois.png" for d in DIRECTIONS] + [
    "eta_band_map_max_all_rois.png"
]


def plot_buildings(ax, buildings, *, over_wind: bool = True):
    alpha = 0.8 if over_wind else 0.95
    buildings.plot(ax=ax, facecolor="#e9e9e4", edgecolor="#3a3a3a",
                   linewidth=0.3, alpha=alpha, zorder=5)


def wind_basemap(ax, roi_id, direction, plot_bounds):
    try:
        cfd = common.read_cfd_wind_points(roi_id, direction)
    except FileNotFoundError as exc:
        ax.text(0.5, 0.5, f"[MISSING CFD FIELD]\nDD{direction} slice unavailable",
                ha="center", va="center", transform=ax.transAxes, fontsize=11,
                bbox=dict(facecolor="white", edgecolor=common.HAIRLINE, alpha=0.9),
                zorder=3)
        print(f"MISSING CFD: {exc}")
        return None
    Xi, Yi, Zi = common.interpolate_cfd_grid(cfd, plot_bounds)
    Zi = np.clip(Zi, 0, WIND_VMAX)
    levels = np.linspace(0, WIND_VMAX, 21)
    contour = ax.contourf(Xi, Yi, Zi, levels=levels, cmap=common.WIND_CMAP,
                          vmin=0, vmax=WIND_VMAX, alpha=0.85, zorder=1)
    ax.contour(Xi, Yi, Zi, levels=np.linspace(0, WIND_VMAX, 6),
               colors="white", linewidths=0.3, alpha=0.45, zorder=2)
    return contour


def plot_band_points(ax, df, band_col):
    for band in ETA_BANDS:  # Below-loaded first -> Exceeding-CWS on top
        sub = df[df[band_col].eq(band)]
        if sub.empty:
            continue
        st = POINT_STYLE[band]
        ax.scatter(sub["x"], sub["y"], s=st["s"], c=BAND_COLORS[band],
                   edgecolors="black", linewidths=st["lw"], alpha=0.95,
                   label=band, zorder=st["zorder"])


def band_counts(df, band_col):
    c = df[band_col].value_counts()
    return {b: int(c.get(b, 0)) for b in ETA_BANDS}


def render_panel_figure(rois, buildings_by_roi, df_by_roi, band_col,
                        direction_for_wind, suptitle, stats_title, out_name,
                        *, draw_wind: bool = True):
    aspects = [
        common.extent_aspect(buildings_by_roi[r].total_bounds, pad=BUILD_PAD)
        for r in rois
    ]
    fig, axes, sax = common.make_roi_grid(rois, aspects)
    contour = None
    entries = []
    for i, roi_id in enumerate(rois):
        ax = axes[roi_id]
        b = list(buildings_by_roi[roi_id].total_bounds)
        pb = [b[0] - BUILD_PAD, b[1] - BUILD_PAD, b[2] + BUILD_PAD, b[3] + BUILD_PAD]
        if draw_wind:
            c = wind_basemap(ax, roi_id, direction_for_wind, pb)
            contour = c if c is not None else contour
        plot_buildings(ax, buildings_by_roi[roi_id], over_wind=draw_wind)
        plot_band_points(ax, df_by_roi[roi_id], band_col)
        ax.set_xlim(pb[0], pb[2])
        ax.set_ylim(pb[1], pb[3])
        ax.set_aspect("equal", adjustable="box")
        common.add_north_arrow(ax)
        common.add_scale_bar(ax)
        common.style_map_axis(ax, show_ylabel=(i == 0))
        roi_num = roi_id.replace("roi", "")
        ax.set_title(f"ROI {roi_num}", fontsize=12)
        cnt = band_counts(df_by_roi[roi_id], band_col)
        entries.append(
            (
                f"ROI {roi_num}",
                "Valid trees          {v:,}\nExceeding-CWS        {e:,}\n"
                "Loaded-subcritical   {l:,}\nBelow-loaded         {b:,}".format(
                    v=len(df_by_roi[roi_id]),
                    e=cnt["Exceeding-CWS"],
                    l=cnt["Loaded-subcritical"],
                    b=cnt["Below-loaded"],
                ),
            )
        )
    fig.suptitle(suptitle, fontsize=13.5, fontweight="semibold")
    common.render_stats_panel(sax, stats_title, entries)
    if contour is not None:
        cbw = fig.colorbar(contour, ax=[axes[r] for r in rois], location="bottom",
                           aspect=42, shrink=0.6, pad=0.01, ticks=WIND_TICKS)
        cbw.set_label(
            rf"DD{direction_for_wind} $U_{{horiz}}$ at DTM+10 m "
            r"(m s$^{-1}$, capped at 20)"
        )
        cbw.ax.tick_params(length=2.5, width=0.7)
        cbw.outline.set_edgecolor(common.HAIRLINE)
        cbw.outline.set_linewidth(0.8)
    handles = [
        mpatches.Patch(facecolor=BAND_COLORS[b], edgecolor="black",
                       label=BAND_LABEL[b])
        for b in ETA_BANDS
    ]
    common.legend_bottom(fig, handles, title="Mean-wind CWS-ratio class")
    common.save_figure(fig, out_name, tight=False)


def main() -> None:
    common.ensure_dirs()
    common.purge(figure_names=LEGACY_FIGURES + NEW_FIGURES)

    long = pd.read_csv(LONG_CSV)
    summary = pd.read_csv(SUMMARY_CSV)
    # Long table has no x/y -> join coords from the summary table.
    coords = summary[["roi_id", "tree_id", "x", "y"]].drop_duplicates(
        ["roi_id", "tree_id"]
    )
    long = long.merge(coords, on=["roi_id", "tree_id"], how="left")
    rois = common.sort_rois(long["roi_id"].unique())
    buildings_by_roi = {r: common.read_buildings(r) for r in rois}

    # --- 1. per-direction eta_band maps ---
    for direction in DIRECTIONS:
        sub = long[long["direction_deg"].eq(direction)]
        df_by_roi = {r: sub[sub["roi_id"].eq(r)].copy() for r in rois}
        render_panel_figure(
            rois,
            buildings_by_roi,
            df_by_roi,
            "eta_band",
            direction,
            f"Mean-wind CWS-ratio class by direction (DD{direction})",
            f"Per-ROI band count (DD{direction})",
            f"eta_band_map_DD{direction}_all_rois.png",
        )

    # --- 2. worst-case eta_band map (DD260 basemap) ---
    agg = summary[summary["aggregation_valid"].eq(True)].copy()
    df_by_roi = {r: agg[agg["roi_id"].eq(r)].copy() for r in rois}
    render_panel_figure(
        rois,
        buildings_by_roi,
        df_by_roi,
        "eta_band_max_mean",
        None,
        "Worst-case mean-wind CWS-ratio class across DD220/DD260/DD300",
        "Per-ROI worst-case band",
        "eta_band_map_max_all_rois.png",
        draw_wind=False,
    )

    print("=== Step 6 eta-band maps (combined, equal-height 3-ROI panels) ===")
    print(f"Bands: {ETA_BANDS}")
    print(f"Wind basemap: 0-{WIND_VMAX:.0f} m/s, ticks {WIND_TICKS} "
          f"(cmap {common.WIND_CMAP}) for per-direction maps; "
          f"worst-case map has NO wind basemap (buildings + band points only)")
    print(f"Generated files: {len(NEW_FIGURES)}")
    for n in NEW_FIGURES:
        print(n)


if __name__ == "__main__":
    main()
