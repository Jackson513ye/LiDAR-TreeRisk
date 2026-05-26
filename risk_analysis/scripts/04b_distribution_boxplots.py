#!/usr/bin/env python3
"""Figures B and C: cross-ROI exposure and CWS distribution boxplots."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd


COMMON_PATH = Path(__file__).with_name("04_common.py")
spec = importlib.util.spec_from_file_location("step6_common", COMMON_PATH)
common = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(common)


EXPOSURE_CSV = common.TABLES_DIR / "tree_directional_exposure.csv"
CWS_CSV = common.TABLES_DIR / "tree_cws_2H.csv"


def grouped_boxplot(ax, data, group_col, hue_col, value_col, groups, hues, colors, ylabel, title):
    width = 0.22 if len(hues) >= 3 else 0.28
    centers = np.arange(len(groups))
    offsets = np.linspace(-width * (len(hues) - 1) / 2, width * (len(hues) - 1) / 2, len(hues))
    legend_handles = []
    for offset, hue in zip(offsets, hues):
        values = [
            data.loc[data[group_col].eq(group) & data[hue_col].eq(hue), value_col].dropna().to_numpy()
            for group in groups
        ]
        bp = ax.boxplot(
            values,
            positions=centers + offset,
            widths=width * 0.82,
            patch_artist=True,
            showfliers=True,
            flierprops=dict(marker=".", markersize=2.2, markeredgecolor=colors[hue], alpha=0.35),
            medianprops=dict(color="black", linewidth=1.1),
            whiskerprops=dict(color="#555555", linewidth=0.8),
            capprops=dict(color="#555555", linewidth=0.8),
        )
        for patch in bp["boxes"]:
            patch.set_facecolor(colors[hue])
            patch.set_edgecolor("#404040")
            patch.set_alpha(0.72)
        legend_handles.append(mpatches.Patch(facecolor=colors[hue], edgecolor="#404040", label=str(hue), alpha=0.72))

    ax.set_xticks(centers)
    ax.set_xticklabels([common.roi_pretty(group) for group in groups])
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis="y", color="#dddddd", linewidth=0.6)
    ax.legend(handles=legend_handles, frameon=True, loc="upper right", title=hue_col.replace("_", " "))


def main() -> None:
    common.ensure_dirs()
    common.purge(
        figure_names=[
            "Aitheta_distribution_by_roi_direction.png",
            "CWS_distribution_by_roi.png",
            "CWS_distribution_by_roi_byU.png",
        ]
    )
    generated = []

    exposure = pd.read_csv(EXPOSURE_CSV)
    exposure = exposure.loc[exposure["valid_cfd_sample"].eq(True)].copy()
    rois = common.sort_rois(exposure["roi_id"].unique())
    directions = [d for d in common.DIRECTION_ORDER if d in set(exposure["direction_deg"])]
    dir_colors = {220: "#1f77b4", 260: "#ff7f0e", 300: "#2ca02c"}

    fig, ax = plt.subplots(figsize=(8.6, 5.3))
    grouped_boxplot(
        ax,
        exposure,
        "roi_id",
        "direction_deg",
        "A_i_theta",
        rois,
        directions,
        dir_colors,
        r"$A_{i,\theta}$",
        "Cross-ROI distribution of directional exposure factor",
    )
    fig.tight_layout()
    out = "Aitheta_distribution_by_roi_direction.png"
    common.save_figure(fig, out)
    generated.append(out)

    cws = pd.read_csv(CWS_CSV)
    cws = cws.loc[cws["valid_cws"].eq(True)].copy()
    rois = common.sort_rois(cws["roi_id"].unique())

    mode_colors = {"breakage": "#9467bd", "overturning": "#8c564b"}
    modes = [m for m in ["breakage", "overturning"] if m in set(cws["failure_mode"])]
    fig, ax = plt.subplots(figsize=(8.6, 5.3))
    grouped_boxplot(
        ax,
        cws,
        "roi_id",
        "failure_mode",
        "CWS_min",
        rois,
        modes,
        mode_colors,
        r"$CWS_{min}$ (m s$^{-1}$)",
        "Cross-ROI distribution of critical wind speed CWS_min (2H)",
    )
    fig.tight_layout()
    out = "CWS_distribution_by_roi.png"
    common.save_figure(fig, out)
    generated.append(out)

    type_colors = {"U1": "#4c78a8", "U2": "#f58518", "U3": "#54a24b", "U4": "#b279a2"}
    types = [t for t in ["U1", "U2", "U3", "U4"] if t in set(cws["functional_type"])]
    fig, ax = plt.subplots(figsize=(9.4, 5.3))
    grouped_boxplot(
        ax,
        cws,
        "roi_id",
        "functional_type",
        "CWS_min",
        rois,
        types,
        type_colors,
        r"$CWS_{min}$ (m s$^{-1}$)",
        "Critical wind speed distribution by functional type",
    )
    fig.tight_layout()
    out = "CWS_distribution_by_roi_byU.png"
    common.save_figure(fig, out)
    generated.append(out)

    print("=== Figures B/C distribution boxplots ===")
    print(f"Generated files: {len(generated)}")
    for path in generated:
        print(path)


if __name__ == "__main__":
    main()
