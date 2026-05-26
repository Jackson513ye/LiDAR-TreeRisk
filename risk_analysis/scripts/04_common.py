"""Shared helpers for Stage-1 Step 6 figures and tables.

Dual-location output (background §8.2.1): every figure / table is written to the
Step 6 stage archive first, then mirrored byte-for-byte to the aggregate dir.

Method update (Step 6 prompt): the deprecated Low/Near-critical/High and
Stable-high/Direction-sensitive-high taxonomies are gone. Mean-wind diagnostics
use Step 5's `n_loaded_mean = count(eta >= 0.7)` collapsed to 3 categories.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import geopandas as gpd
import matplotlib as mpl
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.interpolate import griddata


# ---------------------------------------------------------------------------
# Shared visual identity (applied on import). One restrained, colour-blind-safe
# palette is reused for every Step 6/7 figure so the thesis reads consistently.
# ---------------------------------------------------------------------------
INK = "#33404a"          # primary text / labels
MUTED = "#5b6770"        # ticks, secondary text
HAIRLINE = "#9aa7b1"     # axis spines / light frames
BUILDING_FACE = "#eceff1"
BUILDING_EDGE = "#9aa7b1"

# Sequential map colour scale (perceptually uniform, print-friendly).
SEQ_CMAP = "cividis"
# CFD wind-field basemap: intuitive cool->warm, softer than turbo.
WIND_CMAP = "Spectral_r"


def apply_thesis_style() -> None:
    mpl.rcParams.update(
        {
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.dpi": 300,
            "font.size": 10.5,
            "axes.titlesize": 12,
            "axes.titleweight": "semibold",
            "axes.titlecolor": INK,
            "axes.labelsize": 10,
            "axes.labelcolor": INK,
            "axes.edgecolor": HAIRLINE,
            "axes.linewidth": 0.8,
            "text.color": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.frameon": False,
            "legend.fontsize": 9.5,
            "axes.grid": False,
        }
    )


apply_thesis_style()


PROJECT_ROOT = Path("/Volumes/Elements/thesis_data")
RISK_ROOT = PROJECT_ROOT / "risk_analysis"

# Inputs (aggregate dir; byte-identical to the stage archives of Steps 3/4/5).
TABLES_DIR = RISK_ROOT / "tables"
FIGURES_DIR = RISK_ROOT / "figures"

# Dual-location output targets.
AGG_TBL_DIR = TABLES_DIR
AGG_FIG_DIR = FIGURES_DIR
STAGE_TBL_DIR = RISK_ROOT / "results/step06_cross_roi_diagnostics/tables"
STAGE_FIG_DIR = RISK_ROOT / "results/step06_cross_roi_diagnostics/figures"

BUILDING_DIR = PROJECT_ROOT / "roi_tree/buildings_inside_roi"
# The slices live under cfd_results/ (the project-root path in the prompt/background
# is the logical name; the data is physically here).
CFD_DIR = PROJECT_ROOT / "cfd_results/cfd_z10_wind_fields_roi1-3_DD220-260-300"
WIND_SAMPLES_CSV = PROJECT_ROOT / "roi_tree/extracted_results/all_roi_wind_point_samples.csv"

CRS_RD = "EPSG:28992"
ROI_LABEL = {"roi1": "ROI 1", "roi2": "ROI 2", "roi3": "ROI 3"}
ROI_ORDER = ["roi1", "roi2", "roi3"]
DIRECTION_ORDER = [220, 260, 300]
BASEMAP_DIRECTION = 260  # S3 / DD260 shared basemap

# Mean-wind loaded-count diagnostic categories (n_loaded_mean collapsed to 3).
LOADED_KEYS = ["loaded_0", "loaded_1", "loaded_2plus"]
LOADED_LABEL = {
    "loaded_0": "0 loaded directions",
    "loaded_1": "1 loaded direction",
    "loaded_2plus": "2-3 loaded directions",
}
LOADED_COLORS = {
    "loaded_0": "#cdd6df",
    "loaded_1": "#e7a13d",
    "loaded_2plus": "#b5402f",
}


def loaded_key(n_loaded_mean) -> str:
    """Map n_loaded_mean (0/1/2/3) to one of the 3 diagnostic category keys."""
    if pd.isna(n_loaded_mean):
        return "loaded_0"
    n = int(n_loaded_mean)
    if n <= 0:
        return "loaded_0"
    if n == 1:
        return "loaded_1"
    return "loaded_2plus"


def ensure_dirs() -> None:
    for d in (AGG_FIG_DIR, AGG_TBL_DIR, STAGE_FIG_DIR, STAGE_TBL_DIR):
        d.mkdir(parents=True, exist_ok=True)


def purge(figure_names: list[str] | None = None, table_names: list[str] | None = None) -> None:
    """Redo-experiment rule: delete prior outputs in stage AND aggregate dirs."""
    for name in figure_names or []:
        for d in (STAGE_FIG_DIR, AGG_FIG_DIR):
            p = d / name
            if p.exists():
                p.unlink()
                print(f"removed stale: {p}")
    for name in table_names or []:
        for d in (STAGE_TBL_DIR, AGG_TBL_DIR):
            p = d / name
            if p.exists():
                p.unlink()
                print(f"removed stale: {p}")


def sort_rois(values) -> list[str]:
    values = list(values)
    ordered = [roi for roi in ROI_ORDER if roi in values]
    ordered.extend(sorted(set(values) - set(ordered)))
    return ordered


def roi_pretty(roi_id: str) -> str:
    return ROI_LABEL.get(roi_id, roi_id.upper())


def read_buildings(roi_id: str) -> gpd.GeoDataFrame:
    path = BUILDING_DIR / f"{roi_id}_lod22_buildings_inside_roi.geojson"
    gdf = gpd.read_file(path)
    if gdf.crs is None:
        gdf = gdf.set_crs(CRS_RD)
    elif str(gdf.crs).upper() != CRS_RD:
        gdf = gdf.to_crs(CRS_RD)
    return gdf[~gdf.geometry.is_empty & gdf.geometry.notna()].copy()


def convex_hull_area_km2(buildings: gpd.GeoDataFrame) -> float:
    hull = buildings.geometry.union_all().convex_hull
    return float(hull.area / 1_000_000)


def points_gdf(df: pd.DataFrame, x_col: str = "x", y_col: str = "y") -> gpd.GeoDataFrame:
    clean = df.dropna(subset=[x_col, y_col]).copy()
    return gpd.GeoDataFrame(
        clean,
        geometry=gpd.points_from_xy(clean[x_col], clean[y_col]),
        crs=CRS_RD,
    )


def set_map_extent(ax, buildings, points=None, pad: float = 35) -> None:
    bounds = list(buildings.total_bounds)
    if points is not None and len(points) > 0:
        pb = points.total_bounds
        bounds = [
            min(bounds[0], pb[0]),
            min(bounds[1], pb[1]),
            max(bounds[2], pb[2]),
            max(bounds[3], pb[3]),
        ]
    ax.set_xlim(bounds[0] - pad, bounds[2] + pad)
    ax.set_ylim(bounds[1] - pad, bounds[3] + pad)
    ax.set_aspect("equal", adjustable="box")


def add_north_arrow(ax, loc=(0.94, 0.92), size=0.055) -> None:
    x, y = loc
    ax.annotate(
        "N",
        xy=(x, y),
        xytext=(x, y - size),
        xycoords="axes fraction",
        ha="center",
        va="center",
        fontsize=10,
        fontweight="bold",
        arrowprops=dict(arrowstyle="-|>", color="black", lw=1.2),
        zorder=50,
    )


def add_scale_bar(ax, length_m: int = 100, loc=(0.06, 0.06)) -> None:
    xmin, xmax = ax.get_xlim()
    ymin, ymax = ax.get_ylim()
    x0 = xmin + loc[0] * (xmax - xmin)
    y0 = ymin + loc[1] * (ymax - ymin)
    ax.plot([x0, x0 + length_m], [y0, y0], color="black", lw=2.2, solid_capstyle="butt", zorder=50)
    tick = 0.008 * (ymax - ymin)
    ax.plot([x0, x0], [y0 - tick, y0 + tick], color="black", lw=1.5, zorder=50)
    ax.plot([x0 + length_m, x0 + length_m], [y0 - tick, y0 + tick], color="black", lw=1.5, zorder=50)
    ax.text(
        x0 + length_m / 2,
        y0 + 2.2 * tick,
        f"{length_m} m",
        ha="center",
        va="bottom",
        fontsize=8,
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=1.5),
        zorder=51,
    )


def add_annotation_box(ax, text: str, loc=(0.02, 0.98), va="top") -> None:
    ax.text(
        loc[0],
        loc[1],
        text,
        transform=ax.transAxes,
        ha="left",
        va=va,
        fontsize=8.5,
        linespacing=1.25,
        bbox=dict(facecolor="white", edgecolor="#777777", alpha=0.88, boxstyle="round,pad=0.35"),
        zorder=60,
    )


def style_map_axis(ax, *, show_ylabel: bool = True) -> None:
    ax.set_xlabel("RD New X (m)")
    ax.set_ylabel("RD New Y (m)" if show_ylabel else "")
    ax.ticklabel_format(style="plain", useOffset=False)
    ax.tick_params(length=2.5, width=0.7)
    for spine in ax.spines.values():
        spine.set_edgecolor(HAIRLINE)
        spine.set_linewidth(0.8)


# ---------------------------------------------------------------------------
# Multi-ROI panel layout: three maps share one legend / colourbar (placed
# outside the axes, at the bottom) and one combined right-hand stats panel.
# ---------------------------------------------------------------------------
def union_bounds(buildings, points=None) -> list[float]:
    """Merged (xmin, ymin, xmax, ymax) of buildings and optional points."""
    b = list(buildings.total_bounds)
    if points is not None and len(points) > 0:
        pb = points.total_bounds
        b = [min(b[0], pb[0]), min(b[1], pb[1]), max(b[2], pb[2]), max(b[3], pb[3])]
    return b


def extent_aspect(bounds, pad: float = 0.0) -> float:
    """width/height ratio of a padded (xmin, ymin, xmax, ymax) extent."""
    xmin, ymin, xmax, ymax = bounds
    dx = (xmax - xmin) + 2 * pad
    dy = (ymax - ymin) + 2 * pad
    return float(dx / dy) if dy else 1.0


def make_roi_grid(
    rois: list[str],
    aspects: list[float],
    *,
    map_h: float = 5.2,
    stats: bool = True,
    stats_w: float = 0.62,
):
    """Return (fig, {roi: ax}, stats_ax).

    One row of equal-aspect map panels + an optional narrow text panel for the
    combined cross-ROI statistics. Each map column is sized to its own data
    aspect ratio so all three maps render at the same height with no squashing,
    and constrained_layout keeps the shared colourbar / single bottom legend /
    suptitle from overlapping.
    """
    n = len(rois)
    ratios = list(aspects) + ([stats_w] if stats else [])
    fig_w = map_h * sum(ratios) + 1.0
    fig = plt.figure(figsize=(fig_w, map_h + 1.7), constrained_layout=True)
    fig.set_constrained_layout_pads(w_pad=0.04, h_pad=0.04, wspace=0.03, hspace=0.0)
    gs = fig.add_gridspec(1, len(ratios), width_ratios=ratios)
    axes = {}
    for i, roi in enumerate(rois):
        ax = fig.add_subplot(gs[0, i])
        ax.set_anchor("N")  # equal-aspect maps hug the top -> titles align
        axes[roi] = ax
    sax = None
    if stats:
        sax = fig.add_subplot(gs[0, n])
        sax.set_anchor("N")
        sax.axis("off")
    return fig, axes, sax


def legend_bottom(fig, handles, *, title=None, ncol=None) -> None:
    """A single shared legend, placed outside the axes at the figure bottom.

    Relies on the constrained layout from make_roi_grid so it never collides
    with a bottom colourbar or the map panels.
    """
    fig.legend(
        handles=handles,
        loc="outside lower center",
        ncol=ncol or len(handles),
        title=title,
        frameon=False,
        fontsize=10,
        title_fontsize=10.5,
        handletextpad=0.6,
        columnspacing=2.0,
    )


def render_stats_panel(sax, title: str, entries: list[tuple[str, str]]) -> None:
    """Combined statistics for all ROIs in one right-hand card.

    entries: list of (roi heading, multi-line body string).
    """
    sax.set_xlim(0, 1)
    sax.set_ylim(0, 1)
    sax.text(
        0.5,
        0.99,
        title,
        transform=sax.transAxes,
        ha="center",
        va="top",
        fontsize=11,
        fontweight="semibold",
        color=INK,
    )
    body_lines: list[str] = []
    for i, (head, body) in enumerate(entries):
        if i:
            body_lines.append("")
        body_lines.append(head)
        body_lines.extend("  " + ln for ln in body.split("\n"))
    sax.text(
        0.06,
        0.925,
        "\n".join(body_lines),
        transform=sax.transAxes,
        ha="left",
        va="top",
        fontsize=9.4,
        family="DejaVu Sans Mono",
        color="#3a464f",
        linespacing=1.65,
        bbox=dict(
            boxstyle="round,pad=0.6",
            facecolor="#f6f8f9",
            edgecolor=HAIRLINE,
            linewidth=0.8,
        ),
    )


def cfd_affine_coefficients(roi_id: str, direction_deg: int) -> tuple[np.ndarray, np.ndarray]:
    samples = pd.read_csv(
        WIND_SAMPLES_CSV,
        usecols=["roi", "dd", "x", "y", "cfd_x", "cfd_y"],
    )
    df = samples[(samples["roi"].eq(roi_id)) & (samples["dd"].eq(direction_deg))].copy()
    if df.empty:
        raise FileNotFoundError(f"No wind sample rows for {roi_id} DD{direction_deg}")
    df = df.drop_duplicates(["x", "y", "cfd_x", "cfd_y"])
    X = np.column_stack([df["cfd_x"], df["cfd_y"], np.ones(len(df))])
    coef_x, *_ = np.linalg.lstsq(X, df["x"], rcond=None)
    coef_y, *_ = np.linalg.lstsq(X, df["y"], rcond=None)
    return coef_x, coef_y


def transform_cfd_to_rd(raw_x, raw_y, roi_id: str, direction_deg: int):
    coef_x, coef_y = cfd_affine_coefficients(roi_id, direction_deg)
    X = np.column_stack([raw_x, raw_y, np.ones(len(raw_x))])
    return X @ coef_x, X @ coef_y


def read_cfd_wind_points(roi_id: str, direction_deg: int = 260, max_points: int = 90000) -> pd.DataFrame:
    path = CFD_DIR / roi_id / f"DD{direction_deg}" / "U_horizontalSlice_z10.raw"
    if not path.exists():
        raise FileNotFoundError(path)
    raw = np.loadtxt(path, comments="#")
    x_raw, y_raw = raw[:, 0], raw[:, 1]
    u_horiz = np.sqrt(raw[:, 3] ** 2 + raw[:, 4] ** 2)
    x_rd, y_rd = transform_cfd_to_rd(x_raw, y_raw, roi_id, direction_deg)
    df = pd.DataFrame({"x": x_rd, "y": y_rd, "U_horiz": u_horiz})
    if len(df) > max_points:
        df = df.sample(n=max_points, random_state=42).sort_index()
    return df


def interpolate_cfd_grid(cfd: pd.DataFrame, bounds, grid_n: int = 360):
    xmin, ymin, xmax, ymax = bounds
    xi = np.linspace(xmin, xmax, grid_n)
    ny = max(180, int(grid_n * (ymax - ymin) / max((xmax - xmin), 1)))
    yi = np.linspace(ymin, ymax, min(ny, 520))
    Xi, Yi = np.meshgrid(xi, yi)
    Zi = griddata(
        (cfd["x"].to_numpy(), cfd["y"].to_numpy()),
        cfd["U_horiz"].to_numpy(),
        (Xi, Yi),
        method="linear",
    )
    return Xi, Yi, Zi


def save_figure(fig, filename: str, *, tight: bool = True) -> None:
    """Save to the Step 6 stage figure dir, then mirror to the aggregate dir.

    Pass tight=False for constrained_layout figures: bbox_inches="tight" can
    clip an "outside" legend that constrained_layout has already placed.
    """
    stage_path = STAGE_FIG_DIR / filename
    fig.savefig(stage_path, dpi=300, bbox_inches="tight" if tight else None)
    plt.close(fig)
    shutil.copyfile(stage_path, AGG_FIG_DIR / filename)
    print(f"saved: {stage_path}  ->  mirror: {AGG_FIG_DIR / filename}")


def save_table(df: pd.DataFrame, filename: str) -> None:
    """Write to the Step 6 stage table dir, then mirror to the aggregate dir."""
    stage_path = STAGE_TBL_DIR / filename
    df.to_csv(stage_path, index=False)
    shutil.copyfile(stage_path, AGG_TBL_DIR / filename)
    print(f"saved: {stage_path}  ->  mirror: {AGG_TBL_DIR / filename}")
