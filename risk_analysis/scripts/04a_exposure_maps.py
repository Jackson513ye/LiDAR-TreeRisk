#!/usr/bin/env python3
"""Figure A: directional exposure maps for all ROIs.

The three ROIs share one figure (one panel per ROI) at identical panel height,
one shared colour scale / colourbar at the bottom, and one combined right-hand
statistics panel — no per-ROI duplicate images, no in-axes legend or stats box.

  exposure_Amax_map_all_rois.png             A_max points (3 equal-height panels)
  exposure_A_map_DD{220,260,300}_all_rois.png per-direction A points over that
                                              direction's CFD wind field
                                              (wind shown 0-20 m/s; ticks
                                              0/4/8/12/16/20)
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


COMMON_PATH = Path(__file__).with_name("04_common.py")
spec = importlib.util.spec_from_file_location("step6_common", COMMON_PATH)
common = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(common)


EXPOSURE_CSV = common.TABLES_DIR / "tree_directional_exposure.csv"

WIND_VMAX = 20.0
WIND_TICKS = [0, 4, 8, 12, 16, 20]
BUILD_PAD = 45


def plot_buildings(ax, buildings, *, over_wind: bool):
    if over_wind:
        buildings.plot(ax=ax, facecolor="#f4f4ee", edgecolor="#52514c",
                        linewidth=0.3, alpha=0.78, zorder=5)
    else:
        buildings.plot(ax=ax, facecolor=common.BUILDING_FACE,
                        edgecolor=common.BUILDING_EDGE, linewidth=0.3,
                        alpha=0.95, zorder=1)


def scatter_points(ax, gdf, value_col, vmax):
    return ax.scatter(
        gdf.geometry.x,
        gdf.geometry.y,
        c=gdf[value_col],
        s=15,
        cmap=common.SEQ_CMAP,
        vmin=0,
        vmax=vmax,
        linewidths=0.15,
        edgecolors="black",
        alpha=0.95,
        zorder=20,
    )


def wind_basemap(ax, roi_id, direction, plot_bounds):
    """CFD horizontal-wind contour for one direction, capped at 20 m/s."""
    try:
        cfd = common.read_cfd_wind_points(roi_id, direction)
    except FileNotFoundError as exc:
        ax.text(0.5, 0.5, f"[MISSING DATA]\nDD{direction} CFD slice unavailable",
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


def add_seq_colorbar(fig, mappable, axes_list, label):
    cb = fig.colorbar(mappable, ax=axes_list, location="bottom",
                      aspect=42, shrink=0.6, pad=0.01)
    cb.set_label(label)
    cb.ax.tick_params(length=2.5, width=0.7)
    cb.outline.set_edgecolor(common.HAIRLINE)
    cb.outline.set_linewidth(0.8)
    return cb


def main() -> None:
    common.ensure_dirs()
    exposure = pd.read_csv(EXPOSURE_CSV)
    exposure = exposure.loc[exposure["valid_cfd_sample"].eq(True)].copy()
    rois = common.sort_rois(exposure["roi_id"].unique())
    directions = [d for d in common.DIRECTION_ORDER if d in set(exposure["direction_deg"])]

    legacy = [f"exposure_Amax_map_{r}.png" for r in rois] + [
        f"exposure_A_map_{r}_DD{d}.png" for r in rois for d in directions
    ]
    combined = ["exposure_Amax_map_all_rois.png"] + [
        f"exposure_A_map_DD{d}_all_rois.png" for d in directions
    ]
    common.purge(figure_names=legacy + combined)

    a_vmax = max(1.2, float(np.ceil(exposure["A_i_theta"].max() * 10) / 10))
    generated = []

    amax = (
        exposure.groupby(["roi_id", "tree_id"], as_index=False)
        .agg(A_max=("A_i_theta", "max"), x=("x", "first"), y=("y", "first"))
    )

    # ----- A_max (worst direction): points only, equal-height panels -----
    buildings_by_roi = {r: common.read_buildings(r) for r in rois}
    gdf_amax = {r: common.points_gdf(amax[amax["roi_id"].eq(r)]) for r in rois}
    aspects = [
        common.extent_aspect(
            common.union_bounds(buildings_by_roi[r], gdf_amax[r]), pad=35
        )
        for r in rois
    ]
    fig, axes, sax = common.make_roi_grid(rois, aspects)
    sc = None
    entries = []
    for i, roi_id in enumerate(rois):
        ax = axes[roi_id]
        plot_buildings(ax, buildings_by_roi[roi_id], over_wind=False)
        sc = scatter_points(ax, gdf_amax[roi_id], "A_max", a_vmax)
        common.set_map_extent(ax, buildings_by_roi[roi_id], gdf_amax[roi_id])
        common.add_north_arrow(ax)
        common.add_scale_bar(ax)
        common.style_map_axis(ax, show_ylabel=(i == 0))
        roi_num = roi_id.replace("roi", "")
        ax.set_title(f"ROI {roi_num}", fontsize=12)
        d = gdf_amax[roi_id]
        entries.append(
            (
                f"ROI {roi_num}",
                "Trees   {n:,}\nMedian  {med:.3f}\nP95     {p95:.3f}".format(
                    n=len(d),
                    med=d["A_max"].median(),
                    p95=d["A_max"].quantile(0.95),
                ),
            )
        )
    fig.suptitle(
        r"Maximum directional exposure factor $A_{max}$ across ROIs",
        fontsize=13.5, fontweight="semibold",
    )
    add_seq_colorbar(fig, sc, [axes[r] for r in rois], r"$A_{max}$")
    common.render_stats_panel(sax, r"Per-ROI $A_{max}$", entries)
    common.save_figure(fig, "exposure_Amax_map_all_rois.png", tight=False)
    generated.append("exposure_Amax_map_all_rois.png")

    # ----- per-direction A: tree points over that direction's wind field -----
    for direction in directions:
        plot_bounds_by_roi = {}
        gdf_dir = {}
        for roi_id in rois:
            b = buildings_by_roi[roi_id].total_bounds
            plot_bounds_by_roi[roi_id] = [
                b[0] - BUILD_PAD, b[1] - BUILD_PAD, b[2] + BUILD_PAD, b[3] + BUILD_PAD
            ]
            roi_dir = exposure[
                exposure["roi_id"].eq(roi_id) & exposure["direction_deg"].eq(direction)
            ].copy()
            gdf_dir[roi_id] = common.points_gdf(roi_dir)
        aspects = [
            common.extent_aspect(buildings_by_roi[r].total_bounds, pad=BUILD_PAD)
            for r in rois
        ]
        fig, axes, sax = common.make_roi_grid(rois, aspects)
        sc = None
        contour = None
        entries = []
        for i, roi_id in enumerate(rois):
            ax = axes[roi_id]
            pb = plot_bounds_by_roi[roi_id]
            c = wind_basemap(ax, roi_id, direction, pb)
            contour = c if c is not None else contour
            plot_buildings(ax, buildings_by_roi[roi_id], over_wind=True)
            sc = scatter_points(ax, gdf_dir[roi_id], "A_i_theta", a_vmax)
            ax.set_xlim(pb[0], pb[2])
            ax.set_ylim(pb[1], pb[3])
            ax.set_aspect("equal", adjustable="box")
            common.add_north_arrow(ax)
            common.add_scale_bar(ax)
            common.style_map_axis(ax, show_ylabel=(i == 0))
            roi_num = roi_id.replace("roi", "")
            ax.set_title(f"ROI {roi_num}", fontsize=12)
            d = gdf_dir[roi_id]
            entries.append(
                (
                    f"ROI {roi_num}",
                    "Trees   {n:,}\nMedian  {med:.3f}\nP95     {p95:.3f}".format(
                        n=len(d),
                        med=d["A_i_theta"].median(),
                        p95=d["A_i_theta"].quantile(0.95),
                    ),
                )
            )
        fig.suptitle(
            rf"Directional exposure factor $A_{{i,\theta}}$ over the DD{direction} "
            rf"wind field, across ROIs",
            fontsize=13.5, fontweight="semibold",
        )
        # Two stacked bottom colourbars: wind field (0-20) then exposure factor.
        if contour is not None:
            cbw = fig.colorbar(
                contour, ax=[axes[r] for r in rois], location="bottom",
                aspect=42, shrink=0.6, pad=0.01, ticks=WIND_TICKS,
            )
            cbw.set_label(
                rf"DD{direction} $U_{{horiz}}$ at DTM+10 m (m s$^{{-1}}$, capped at 20)"
            )
            cbw.ax.tick_params(length=2.5, width=0.7)
            cbw.outline.set_edgecolor(common.HAIRLINE)
            cbw.outline.set_linewidth(0.8)
        add_seq_colorbar(fig, sc, [axes[r] for r in rois], r"$A_{i,\theta}$")
        common.render_stats_panel(sax, rf"Per-ROI $A_{{i,\theta}}$ (DD{direction})", entries)
        out = f"exposure_A_map_DD{direction}_all_rois.png"
        common.save_figure(fig, out, tight=False)
        generated.append(out)

    print("=== Figure A exposure maps (combined, equal-height 3-ROI panels) ===")
    print(f"A colour scale: 0 to {a_vmax:.2f}  (cmap: {common.SEQ_CMAP})")
    print(f"Wind basemap: 0-{WIND_VMAX:.0f} m/s, ticks {WIND_TICKS}  (cmap: {common.WIND_CMAP})")
    print(f"Generated files: {len(generated)}")
    for path in generated:
        print(path)


if __name__ == "__main__":
    main()
