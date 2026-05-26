#!/usr/bin/env python3
"""Step 8 post-processing — ROI 2 neighbourhood sensitivity of 4-class taxonomy.

Consumes:
  tables/tree_cws_ROI2_1H_2H_3H.csv     (Step 8 R output, long: tree x radius)
  tables/tree_directional_exposure.csv  (per-tree per-direction U_h_cfd)
  tables/scenario_wind_gust_factors.csv (scenario_id, direction_deg, G)
  tables/tree_cws_2H.csv                (Stage-1 2H, diagnostic only)

Per tree x radius r in {1H, 2H, 3H}:
  eta_mean_theta_r  = U_h_cfd_theta / CWS_min_r
  eta_gust_theta_r  = U_h_cfd_theta * G_s / CWS_min_r
  n_loaded_mean_r   = sum_theta (eta_mean >= 0.70)
  eta_max_gust_r    = max_theta eta_gust
  label_r:
      Omnidirectionally-loaded if n_loaded_mean_r >= 2
      Directionally-loaded    if n_loaded_mean_r == 1
      Gust-sensitive          if n_loaded_mean_r == 0 and eta_max_gust_r >= 0.70
      Robust-low              otherwise

Outputs:
  tables/tree_label_ROI2_neighbourhood_sensitivity_long.csv
  tables/tree_label_ROI2_neighbourhood_sensitivity_wide.csv
  tables/roi2_neighbourhood_label_transition_1H_2H.csv
  tables/roi2_neighbourhood_label_transition_2H_3H.csv
  tables/roi2_neighbourhood_label_consistency_summary.csv
  figures/roi2_cws_by_radius_boxplot.png
  figures/roi2_neighbourhood_label_counts.png
  figures/roi2_neighbourhood_label_transition_heatmap.png
  figures/roi2_radius_sensitive_label_map.png  (best-effort)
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

RADII = ["1H", "2H", "3H"]
DIRECTIONS = [220, 260, 300]
ETA_LOADED = 0.70

LABEL_ORDER = [
    "Omnidirectionally-loaded",
    "Directionally-loaded",
    "Gust-sensitive",
    "Robust-low",
]
LABEL_COLORS = {
    "Omnidirectionally-loaded": "#a50f15",
    "Directionally-loaded": "#fd8d3c",
    "Gust-sensitive": "#fee08b",
    "Robust-low": "#bdbdbd",
}
RADIUS_COLORS = {"1H": "#1f77b4", "2H": "#2ca02c", "3H": "#d62728"}


def classify_label(n_loaded_mean: float, eta_max_gust: float) -> str:
    if pd.isna(n_loaded_mean) or pd.isna(eta_max_gust):
        return "NA"
    if n_loaded_mean >= 2:
        return "Omnidirectionally-loaded"
    if n_loaded_mean == 1:
        return "Directionally-loaded"
    if eta_max_gust >= ETA_LOADED:
        return "Gust-sensitive"
    return "Robust-low"


def diagnostic_2h_vs_stage1(cws_long: pd.DataFrame, cws_stage1: pd.DataFrame) -> None:
    """Print the diagnostic comparison between the re-run 2H and Stage-1 2H."""
    new2h = cws_long[
        cws_long["neighbourhood_radius"].eq("2H")
        & cws_long["roi_id"].eq("roi2")
        & cws_long["valid_cws"].astype(bool)
    ][["tree_id", "CWS_min"]].rename(columns={"CWS_min": "CWS_new"})
    old2h = cws_stage1[
        cws_stage1["roi_id"].eq("roi2")
        & cws_stage1["valid_cws"].astype(bool)
    ][["tree_id", "CWS_min"]].rename(columns={"CWS_min": "CWS_stage1"})
    cmp_ = new2h.merge(old2h, on="tree_id", how="inner")
    cmp_["abs_diff"] = (cmp_["CWS_new"] - cmp_["CWS_stage1"]).abs()
    cmp_["rel_diff"] = cmp_["abs_diff"] / cmp_["CWS_stage1"]
    print("\n=== 2H re-run vs Stage-1 tree_cws_2H.csv (diagnostic only) ===")
    print(f"  matched valid trees : {len(cmp_)}")
    if len(cmp_) == 0:
        return
    print(f"  median |diff|       : {cmp_['abs_diff'].median():.6f} m/s")
    print(f"  P95 |diff|          : {cmp_['abs_diff'].quantile(0.95):.6f} m/s")
    print(f"  max |diff|          : {cmp_['abs_diff'].max():.6f} m/s")
    print(f"  median rel diff     : {cmp_['rel_diff'].median() * 100:.4f}%")
    print(f"  P95 rel diff        : {cmp_['rel_diff'].quantile(0.95) * 100:.4f}%")


def build_long(cws_long: pd.DataFrame, exposure: pd.DataFrame, gust: pd.DataFrame) -> pd.DataFrame:
    """Long-format: one row per (tree x radius). Contains per-direction etas + label."""
    cws = cws_long[cws_long["roi_id"].eq("roi2")].copy()
    exp = exposure[
        exposure["roi_id"].eq("roi2")
        & exposure["valid_cfd_sample"].astype(bool)
    ][["tree_id", "direction_deg", "U_h_cfd"]].copy()

    # Direction -> gust factor map (S1=220 -> 1.545, S3=260 -> 1.4, S4=300 -> 1.4)
    g_map = dict(zip(gust["direction_deg"].astype(int), gust["G"].astype(float)))
    missing_g = [d for d in DIRECTIONS if d not in g_map]
    if missing_g:
        raise ValueError(f"Missing gust factors for directions: {missing_g}")

    # Pivot exposure to wide on direction
    U_wide = (
        exp.pivot_table(
            index="tree_id",
            columns="direction_deg",
            values="U_h_cfd",
            aggfunc="first",
        )
        .rename(columns={d: f"U_{d}" for d in DIRECTIONS})
        .reset_index()
    )

    df = cws.merge(U_wide, on="tree_id", how="left")

    valid = df["valid_cws"].astype(bool)
    cws_min = df["CWS_min"]

    for d in DIRECTIONS:
        u_col = f"U_{d}"
        eta_mean = np.where(valid & cws_min.gt(0), df[u_col] / cws_min, np.nan)
        eta_gust = np.where(
            valid & cws_min.gt(0), df[u_col] * g_map[d] / cws_min, np.nan
        )
        df[f"eta_mean_{d}"] = eta_mean
        df[f"eta_gust_{d}"] = eta_gust

    eta_mean_arr = df[[f"eta_mean_{d}" for d in DIRECTIONS]].to_numpy()
    eta_gust_arr = df[[f"eta_gust_{d}" for d in DIRECTIONS]].to_numpy()

    with np.errstate(invalid="ignore"):
        loaded_mask = eta_mean_arr >= ETA_LOADED
        df["n_loaded_mean"] = np.where(
            valid.to_numpy(),
            loaded_mask.sum(axis=1),
            np.nan,
        )
        df["eta_max_mean"] = np.where(
            valid.to_numpy(),
            np.nanmax(eta_mean_arr, axis=1),
            np.nan,
        )
        df["eta_max_gust"] = np.where(
            valid.to_numpy(),
            np.nanmax(eta_gust_arr, axis=1),
            np.nan,
        )

    df["label"] = [
        classify_label(n, g) for n, g in zip(df["n_loaded_mean"], df["eta_max_gust"])
    ]
    df.loc[~valid, "label"] = "NA"

    keep = [
        "roi_id",
        "tree_id",
        "functional_type",
        "tree_ht",
        "dbh",
        "x",
        "y",
        "neighbourhood_radius",
        "radius_m",
        "neigh_n",
        "CWS_min",
        "valid_cws",
        "filter_reason",
        "dbh_5cm_flag",
    ]
    keep += [f"U_{d}" for d in DIRECTIONS]
    keep += [f"eta_mean_{d}" for d in DIRECTIONS]
    keep += [f"eta_gust_{d}" for d in DIRECTIONS]
    keep += ["n_loaded_mean", "eta_max_mean", "eta_max_gust", "label"]
    return df[keep]


def build_wide(long_df: pd.DataFrame) -> pd.DataFrame:
    """Wide-format: one row per tree, all radii side-by-side + cross-radius metrics."""
    base = long_df[
        ["tree_id", "functional_type", "tree_ht", "dbh", "x", "y"]
    ].drop_duplicates("tree_id")

    pieces = [base]
    for r in RADII:
        sub = (
            long_df[long_df["neighbourhood_radius"].eq(r)]
            .set_index("tree_id")[
                [
                    "valid_cws",
                    "CWS_min",
                    "n_loaded_mean",
                    "eta_max_mean",
                    "eta_max_gust",
                    "label",
                ]
            ]
            .rename(
                columns={
                    "valid_cws": f"valid_{r}",
                    "CWS_min": f"CWS_{r}",
                    "n_loaded_mean": f"n_loaded_mean_{r}",
                    "eta_max_mean": f"eta_max_mean_{r}",
                    "eta_max_gust": f"eta_max_gust_{r}",
                    "label": f"label_{r}",
                }
            )
            .reset_index()
        )
        pieces.append(sub)

    wide = pieces[0]
    for piece in pieces[1:]:
        wide = wide.merge(piece, on="tree_id", how="left")

    for r in RADII:
        wide[f"valid_{r}"] = wide[f"valid_{r}"].fillna(False).astype(bool)

    all_valid = wide[[f"valid_{r}" for r in RADII]].all(axis=1)
    wide["all3_valid"] = all_valid

    cws_arr = wide[[f"CWS_{r}" for r in RADII]].to_numpy(dtype=float)
    gust_arr = wide[[f"eta_max_gust_{r}" for r in RADII]].to_numpy(dtype=float)

    with np.errstate(invalid="ignore"):
        wide["CWS_range"] = np.nanmax(cws_arr, axis=1) - np.nanmin(cws_arr, axis=1)
        wide["CWS_rel_range"] = np.where(
            wide["CWS_2H"].gt(0), wide["CWS_range"] / wide["CWS_2H"], np.nan
        )
        wide["eta_max_gust_range"] = (
            np.nanmax(gust_arr, axis=1) - np.nanmin(gust_arr, axis=1)
        )

    wide["label_consistent_all3"] = all_valid & (
        wide["label_1H"].eq(wide["label_2H"])
        & wide["label_2H"].eq(wide["label_3H"])
    )
    wide["label_changed_vs_2H"] = all_valid & (
        wide["label_1H"].ne(wide["label_2H"])
        | wide["label_3H"].ne(wide["label_2H"])
    )
    return wide


def transition_matrix(wide: pd.DataFrame, src: str, dst: str) -> pd.DataFrame:
    sub = wide[wide["all3_valid"]]
    rows = []
    for from_lab in LABEL_ORDER:
        row = {"from": from_lab}
        n_from = int(sub[f"label_{src}"].eq(from_lab).sum())
        row["n_from"] = n_from
        for to_lab in LABEL_ORDER:
            n = int(
                (sub[f"label_{src}"].eq(from_lab) & sub[f"label_{dst}"].eq(to_lab)).sum()
            )
            row[to_lab] = n
        rows.append(row)
    df = pd.DataFrame(rows)
    return df[["from", "n_from", *LABEL_ORDER]]


def build_consistency_summary(wide: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for r in RADII:
        valid = wide[wide[f"valid_{r}"]]
        counts = valid[f"label_{r}"].value_counts().reindex(LABEL_ORDER, fill_value=0)
        rows.append(
            {
                "metric": f"label_counts_{r}",
                "n_valid": int(len(valid)),
                **{f"n_{lab}": int(counts[lab]) for lab in LABEL_ORDER},
            }
        )

    sub = wide[wide["all3_valid"]]
    n_all3 = len(sub)
    n_consistent = int(sub["label_consistent_all3"].sum())
    n_changed = int(sub["label_changed_vs_2H"].sum())

    def q(s, p):
        return float(s.quantile(p)) if len(s) else np.nan

    rows.append(
        {
            "metric": "consistency_all3",
            "n_all3_valid": n_all3,
            "n_consistent": n_consistent,
            "p_consistent": (n_consistent / n_all3) if n_all3 else np.nan,
            "n_changed_vs_2H": n_changed,
            "p_changed_vs_2H": (n_changed / n_all3) if n_all3 else np.nan,
            "CWS_range_median": q(sub["CWS_range"], 0.5),
            "CWS_range_p95": q(sub["CWS_range"], 0.95),
            "CWS_rel_range_median": q(sub["CWS_rel_range"], 0.5),
            "CWS_rel_range_p95": q(sub["CWS_rel_range"], 0.95),
            "eta_max_gust_range_median": q(sub["eta_max_gust_range"], 0.5),
            "eta_max_gust_range_p95": q(sub["eta_max_gust_range"], 0.95),
        }
    )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def plot_cws_boxplot(wide: pd.DataFrame, out: Path) -> None:
    data, labels = [], []
    for r in RADII:
        v = wide.loc[wide[f"valid_{r}"], f"CWS_{r}"].dropna()
        data.append(v.to_numpy())
        labels.append(f"{r}\n(n={len(v)})")
    fig, ax = plt.subplots(figsize=(7.0, 5.2))
    bp = ax.boxplot(
        data,
        labels=labels,
        patch_artist=True,
        widths=0.55,
        showmeans=True,
        meanprops={
            "marker": "D",
            "markerfacecolor": "white",
            "markeredgecolor": "black",
            "markersize": 6,
        },
        medianprops={"color": "black", "lw": 1.4},
    )
    for patch, r in zip(bp["boxes"], RADII):
        patch.set_facecolor(RADIUS_COLORS[r])
        patch.set_alpha(0.6)
    for i, v in enumerate(data):
        if len(v):
            ax.text(
                i + 1,
                np.nanmax(v) + 1.2,
                f"median={np.nanmedian(v):.1f}",
                ha="center",
                fontsize=8,
                color="#333333",
            )
    ax.set_ylabel("CWS_min (m/s)")
    ax.set_xlabel("Neighbourhood radius")
    ax.set_title("ROI 2 - CWS_min by neighbourhood radius")
    ax.grid(axis="y", color="#dddddd", linewidth=0.6)
    fig.tight_layout()
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"saved: {out}")


def plot_label_counts(wide: pd.DataFrame, out: Path) -> None:
    counts = {}
    for r in RADII:
        v = wide[wide[f"valid_{r}"]]
        counts[r] = v[f"label_{r}"].value_counts().reindex(LABEL_ORDER, fill_value=0)
    df_counts = pd.DataFrame(counts).T[LABEL_ORDER]

    fig, ax = plt.subplots(figsize=(8.4, 5.4))
    bottom = np.zeros(len(RADII))
    x = np.arange(len(RADII))
    for lab in LABEL_ORDER:
        vals = df_counts[lab].to_numpy()
        ax.bar(
            x,
            vals,
            bottom=bottom,
            color=LABEL_COLORS[lab],
            label=lab,
            edgecolor="white",
        )
        for i, (v, b) in enumerate(zip(vals, bottom)):
            if v > 0:
                ax.text(
                    x[i],
                    b + v / 2,
                    f"{int(v)}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="black" if lab in ("Robust-low", "Near-critical") else "white",
                    fontweight="bold",
                )
        bottom += vals
    ax.set_xticks(x)
    ax.set_xticklabels([f"{r}\n(n={int(df_counts.loc[r].sum())})" for r in RADII])
    ax.set_ylabel("Tree count")
    ax.set_title(
        f"ROI 2 - Final label counts per neighbourhood radius (threshold {ETA_LOADED:.2f})"
    )
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"saved: {out}")


def plot_transition_heatmap(wide: pd.DataFrame, out: Path) -> None:
    """Three row-normalised transition heatmaps with shared y-axis labels.

    The four row/column class names are identical across panels, so y-tick
    labels are drawn only on the leftmost panel (sharey=True). The "from"
    radius of each panel is encoded in its title (e.g. "1H -> 2H"), and a
    single shared y-axis label "from label" is placed on the leftmost panel.
    """
    sub = wide[wide["all3_valid"]]
    n_total = len(sub)
    transitions = [("1H", "2H"), ("2H", "3H"), ("1H", "3H")]
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 5.0), sharey=True)
    im = None
    for k, (ax, (src, dst)) in enumerate(zip(axes, transitions)):
        mat = np.zeros((len(LABEL_ORDER), len(LABEL_ORDER)), dtype=int)
        for i, cs in enumerate(LABEL_ORDER):
            for j, cd in enumerate(LABEL_ORDER):
                mat[i, j] = int(
                    (sub[f"label_{src}"].eq(cs) & sub[f"label_{dst}"].eq(cd)).sum()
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
            ax.set_ylabel("from label", fontsize=9)
        else:
            ax.tick_params(axis="y", which="both", left=False, labelleft=False)
        ax.set_xlabel(f"to label ({dst})", fontsize=9)
        ax.set_title(f"{src} -> {dst}  (n={n_total})", fontsize=10)
    fig.suptitle(
        "ROI 2 - Final-label transitions across neighbourhood radii (row-normalised)",
        fontsize=11.5,
    )
    fig.colorbar(im, ax=axes, shrink=0.7, label="row share")
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"saved: {out}")


def plot_sensitive_map(wide: pd.DataFrame, out: Path) -> None:
    try:
        buildings = common.read_buildings("roi2")
    except Exception as exc:
        print(f"skip map: {exc}")
        return
    bounds = list(buildings.total_bounds)
    pad = 45
    pb = [bounds[0] - pad, bounds[1] - pad, bounds[2] + pad, bounds[3] + pad]

    sub = wide[wide["all3_valid"]].copy()
    fig, ax = plt.subplots(figsize=(9.0, 7.6))
    buildings.plot(
        ax=ax,
        facecolor="#e6e6e6",
        edgecolor="#404040",
        linewidth=0.25,
        zorder=2,
    )

    stable = sub[~sub["label_changed_vs_2H"]]
    ax.scatter(
        stable["x"],
        stable["y"],
        s=8,
        c="#BFBFBF",
        edgecolors="none",
        alpha=0.55,
        label=f"Consistent (n={len(stable)})",
        zorder=5,
    )
    changed = sub[sub["label_changed_vs_2H"]].copy()
    cat = []
    for _, row in changed.iterrows():
        d1 = row["label_1H"] != row["label_2H"]
        d3 = row["label_3H"] != row["label_2H"]
        if d1 and d3:
            cat.append("both")
        elif d1:
            cat.append("1H")
        else:
            cat.append("3H")
    changed["delta_radius"] = cat
    cmap = {"1H": "#1f77b4", "3H": "#d62728", "both": "#8E44AD"}
    for k, c in cmap.items():
        s = changed[changed["delta_radius"].eq(k)]
        if s.empty:
            continue
        ax.scatter(
            s["x"],
            s["y"],
            s=44,
            c=c,
            edgecolors="black",
            linewidths=0.5,
            alpha=0.95,
            label=f"Label shift @ {k} vs 2H (n={len(s)})",
            zorder=15,
        )

    ax.set_xlim(pb[0], pb[2])
    ax.set_ylim(pb[1], pb[3])
    ax.set_aspect("equal", adjustable="box")
    common.style_map_axis(ax)
    common.add_north_arrow(ax)
    common.add_scale_bar(ax)
    ax.set_title("ROI 2 - Trees whose final label shifts between 1H / 2H / 3H")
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

    cws_long = pd.read_csv(TABLES_DIR / "tree_cws_ROI2_1H_2H_3H.csv")
    exposure = pd.read_csv(TABLES_DIR / "tree_directional_exposure.csv")
    gust = pd.read_csv(TABLES_DIR / "scenario_wind_gust_factors.csv")
    cws_stage1 = pd.read_csv(TABLES_DIR / "tree_cws_2H.csv")

    print("=== Valid CWS counts per radius (ROI 2) ===")
    for r in RADII:
        sub = cws_long[
            cws_long["neighbourhood_radius"].eq(r) & cws_long["roi_id"].eq("roi2")
        ]
        n_valid = int(sub["valid_cws"].astype(bool).sum())
        print(f"  {r}: total={len(sub)}, valid={n_valid}")

    diagnostic_2h_vs_stage1(cws_long, cws_stage1)

    # ---- Build long + wide tables --------------------------------------
    long_df = build_long(cws_long, exposure, gust)
    long_out = TABLES_DIR / "tree_label_ROI2_neighbourhood_sensitivity_long.csv"
    long_df.to_csv(long_out, index=False)
    print(f"\nsaved: {long_out} ({len(long_df)} rows)")

    wide_df = build_wide(long_df)
    wide_out = TABLES_DIR / "tree_label_ROI2_neighbourhood_sensitivity_wide.csv"
    wide_df.to_csv(wide_out, index=False)
    print(f"saved: {wide_out} ({len(wide_df)} rows)")

    # ---- Label counts per radius ---------------------------------------
    print("\n=== Final label counts per radius (each radius valid set) ===")
    for r in RADII:
        v = wide_df[wide_df[f"valid_{r}"]]
        cnt = v[f"label_{r}"].value_counts().reindex(LABEL_ORDER, fill_value=0)
        line = ", ".join(f"{lab}={int(cnt[lab])}" for lab in LABEL_ORDER)
        print(f"  {r} (n={len(v)}): {line}")

    # ---- Transition matrices -------------------------------------------
    tm_1h_2h = transition_matrix(wide_df, "1H", "2H")
    tm_2h_3h = transition_matrix(wide_df, "2H", "3H")
    tm_1h_2h.to_csv(
        TABLES_DIR / "roi2_neighbourhood_label_transition_1H_2H.csv", index=False
    )
    tm_2h_3h.to_csv(
        TABLES_DIR / "roi2_neighbourhood_label_transition_2H_3H.csv", index=False
    )

    print("\n=== Transition 1H -> 2H (rows = label_1H) ===")
    print(tm_1h_2h.to_string(index=False))
    print("\n=== Transition 2H -> 3H (rows = label_2H) ===")
    print(tm_2h_3h.to_string(index=False))

    # ---- Consistency summary -------------------------------------------
    summary = build_consistency_summary(wide_df)
    summary.to_csv(
        TABLES_DIR / "roi2_neighbourhood_label_consistency_summary.csv", index=False
    )

    sub = wide_df[wide_df["all3_valid"]]
    n_all3 = len(sub)
    print("\n=== Consistency across 1H/2H/3H (all3-valid subset) ===")
    if n_all3:
        n_consistent = int(sub["label_consistent_all3"].sum())
        n_changed = int(sub["label_changed_vs_2H"].sum())
        print(f"  n_all3_valid              : {n_all3}")
        print(
            f"  label_consistent_all3     : {n_consistent} "
            f"({n_consistent / n_all3 * 100:.2f}%)"
        )
        print(
            f"  label_changed_vs_2H       : {n_changed} "
            f"({n_changed / n_all3 * 100:.2f}%)"
        )
        print(
            "  CWS_range median/P95      : "
            f"{sub['CWS_range'].median():.3f} / "
            f"{sub['CWS_range'].quantile(0.95):.3f} m/s"
        )
        print(
            "  CWS_rel_range med/P95     : "
            f"{sub['CWS_rel_range'].median() * 100:.2f}% / "
            f"{sub['CWS_rel_range'].quantile(0.95) * 100:.2f}%"
        )
        print(
            "  eta_max_gust_range med/P95: "
            f"{sub['eta_max_gust_range'].median():.4f} / "
            f"{sub['eta_max_gust_range'].quantile(0.95):.4f}"
        )
    else:
        print("  No all3-valid trees.")

    # ---- Figures --------------------------------------------------------
    plot_cws_boxplot(wide_df, FIGURES_DIR / "roi2_cws_by_radius_boxplot.png")
    plot_label_counts(wide_df, FIGURES_DIR / "roi2_neighbourhood_label_counts.png")
    plot_transition_heatmap(
        wide_df, FIGURES_DIR / "roi2_neighbourhood_label_transition_heatmap.png"
    )
    plot_sensitive_map(
        wide_df, FIGURES_DIR / "roi2_radius_sensitive_label_map.png"
    )

    # ---- File existence -------------------------------------------------
    print("\n=== Expected output files ===")
    expected = [
        TABLES_DIR / "tree_cws_ROI2_1H_2H_3H.csv",
        TABLES_DIR / "tree_label_ROI2_neighbourhood_sensitivity_long.csv",
        TABLES_DIR / "tree_label_ROI2_neighbourhood_sensitivity_wide.csv",
        TABLES_DIR / "roi2_neighbourhood_label_transition_1H_2H.csv",
        TABLES_DIR / "roi2_neighbourhood_label_transition_2H_3H.csv",
        TABLES_DIR / "roi2_neighbourhood_label_consistency_summary.csv",
        FIGURES_DIR / "roi2_cws_by_radius_boxplot.png",
        FIGURES_DIR / "roi2_neighbourhood_label_counts.png",
        FIGURES_DIR / "roi2_neighbourhood_label_transition_heatmap.png",
        FIGURES_DIR / "roi2_radius_sensitive_label_map.png",
    ]
    for p in expected:
        print(f"  {'OK' if p.exists() else 'MISSING'}  {p}")


if __name__ == "__main__":
    main()
