"""Step 10 — Variance decomposition of log eta into urban exposure (log A) vs
tree structural vulnerability (-log CWS).

Implements prompt_step10_variance_decomposition.md.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

PROJECT_ROOT = Path("/Volumes/Elements/thesis_data")
TABLES_DIR = PROJECT_ROOT / "risk_analysis/tables"
FIGURES_DIR = PROJECT_ROOT / "risk_analysis/figures"

EXPOSURE_CSV = TABLES_DIR / "tree_directional_exposure.csv"
CWS_CSV = TABLES_DIR / "tree_cws_2H.csv"

OUT_DETAIL_CSV = TABLES_DIR / "variance_decomposition_roi_direction.csv"
OUT_SUMMARY_CSV = TABLES_DIR / "variance_decomposition_summary.csv"
FIG_BAR = FIGURES_DIR / "variance_decomposition_bar.png"
FIG_SCATTER = FIGURES_DIR / "logA_vs_neglogCWS_scatter.png"
FIG_PANEL = FIGURES_DIR / "variance_decomposition_by_direction_panel.png"

U_REF = 15.29
ROI_ORDER = ["roi1", "roi2", "roi3"]
ROI_LABEL = {"roi1": "ROI 1", "roi2": "ROI 2", "roi3": "ROI 3"}
DIRECTION_ORDER = [220, 260, 300]
DIR_COLORS = {220: "#1f77b4", 260: "#2ca02c", 300: "#d62728"}


def load_filtered() -> pd.DataFrame:
    exp = pd.read_csv(EXPOSURE_CSV)
    cws = pd.read_csv(CWS_CSV)

    exp_keep = exp[(exp["valid_cfd_sample"] == True) & (exp["A_i_theta"] > 0)].copy()
    cws_keep = cws[
        (cws["valid_cws"] == True)
        & (cws["filter_reason"] == "valid")
        & (cws["CWS_min"] > 0)
    ].copy()

    df = exp_keep.merge(
        cws_keep[["roi_id", "tree_id", "CWS_min", "dbh_5cm_flag"]],
        on=["roi_id", "tree_id"],
        how="inner",
    )

    df["log_A"] = np.log(df["A_i_theta"])
    df["neg_log_CWS"] = -np.log(df["CWS_min"])
    df["log_eta_direct"] = np.log(df["A_i_theta"] * U_REF / df["CWS_min"])
    df["log_eta_sum"] = df["log_A"] + np.log(U_REF) - np.log(df["CWS_min"])

    max_diff = (df["log_eta_direct"] - df["log_eta_sum"]).abs().max()
    print(f"[check] max |log(A*Uref/CWS) - (logA+log(Uref)-logCWS)| = {max_diff:.3e}")
    assert max_diff < 1e-10, "log identity check failed"

    df["log_eta"] = df["log_eta_direct"]
    return df


def decompose(group: pd.DataFrame) -> dict:
    n = len(group)
    if n < 2:
        return {
            "n": n,
            "var_log_eta": np.nan,
            "var_log_A": np.nan,
            "var_neg_log_CWS": np.nan,
            "cov_XZ": np.nan,
            "share_exposure": np.nan,
            "share_structure": np.nan,
            "cov_share": np.nan,
            "pearson_XZ": np.nan,
            "spearman_XZ": np.nan,
            "var_identity_resid": np.nan,
        }
    X = group["log_A"].to_numpy()
    Z = group["neg_log_CWS"].to_numpy()
    Y = group["log_eta"].to_numpy()
    var_X = float(np.var(X, ddof=1))
    var_Z = float(np.var(Z, ddof=1))
    cov_XZ = float(np.cov(X, Z, ddof=1)[0, 1])
    var_Y = float(np.var(Y, ddof=1))
    denom = var_X + var_Z
    pear = pearsonr(X, Z)[0] if np.std(X) > 0 and np.std(Z) > 0 else np.nan
    spear = spearmanr(X, Z)[0] if np.std(X) > 0 and np.std(Z) > 0 else np.nan
    return {
        "n": n,
        "var_log_eta": var_Y,
        "var_log_A": var_X,
        "var_neg_log_CWS": var_Z,
        "cov_XZ": cov_XZ,
        "share_exposure": var_X / denom if denom > 0 else np.nan,
        "share_structure": var_Z / denom if denom > 0 else np.nan,
        "cov_share": (2 * cov_XZ) / var_Y if var_Y > 0 else np.nan,
        "pearson_XZ": pear,
        "spearman_XZ": spear,
        "var_identity_resid": var_Y - (var_X + var_Z + 2 * cov_XZ),
    }


def build_detail(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for roi in ROI_ORDER:
        for d in DIRECTION_ORDER:
            sub = df[(df["roi_id"] == roi) & (df["direction_deg"] == d)]
            row = {"roi_id": roi, "direction_deg": d}
            row.update(decompose(sub))
            rows.append(row)
    return pd.DataFrame(rows)


def build_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    # per-ROI (pooled across directions)
    for roi in ROI_ORDER:
        sub = df[df["roi_id"] == roi]
        row = {"scope": "per_roi", "roi_id": roi, "direction_deg": "all"}
        row.update(decompose(sub))
        rows.append(row)
    # per-direction (pooled across ROIs)
    for d in DIRECTION_ORDER:
        sub = df[df["direction_deg"] == d]
        row = {"scope": "per_direction", "roi_id": "all", "direction_deg": d}
        row.update(decompose(sub))
        rows.append(row)
    # global
    row = {"scope": "global", "roi_id": "all", "direction_deg": "all"}
    row.update(decompose(df))
    rows.append(row)
    return pd.DataFrame(rows)


def plot_bar(detail: pd.DataFrame, summary: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(11, 5.5))

    cells = []
    for _, r in detail.iterrows():
        cells.append((f"{ROI_LABEL[r['roi_id']]}\n{int(r['direction_deg'])}°", r))
    # add per-ROI summary blocks
    summary_per_roi = summary[summary["scope"] == "per_roi"]
    sep_label = ""
    cells.append((sep_label, None))  # separator
    for _, r in summary_per_roi.iterrows():
        cells.append((f"{ROI_LABEL[r['roi_id']]}\nALL", r))
    cells.append((sep_label, None))
    g = summary[summary["scope"] == "global"].iloc[0]
    cells.append(("GLOBAL\nALL", g))

    x_pos = np.arange(len(cells))
    width = 0.7

    exposure_share = []
    structure_share = []
    cov_share = []
    labels = []
    bar_x = []
    for i, (lab, r) in enumerate(cells):
        labels.append(lab)
        if r is None:
            exposure_share.append(np.nan)
            structure_share.append(np.nan)
            cov_share.append(np.nan)
        else:
            exposure_share.append(r["share_exposure"])
            structure_share.append(r["share_structure"])
            cov_share.append(r["cov_share"])
        bar_x.append(i)

    exposure_share = np.array(exposure_share, dtype=float)
    structure_share = np.array(structure_share, dtype=float)
    cov_share = np.array(cov_share, dtype=float)

    mask = ~np.isnan(exposure_share)
    ax.bar(np.array(bar_x)[mask], exposure_share[mask], width,
           label="share_exposure (Var(log A) / (Var(log A)+Var(-log CWS)))",
           color="#4c78a8")
    ax.bar(np.array(bar_x)[mask], structure_share[mask], width,
           bottom=exposure_share[mask],
           label="share_structure (Var(-log CWS) / sum)",
           color="#f58518")

    # cov_share as overlaid markers/line on twin axis
    ax2 = ax.twinx()
    ax2.axhline(0, color="grey", lw=0.5, ls="--")
    ax2.plot(np.array(bar_x)[mask], cov_share[mask], "kD-", markersize=5,
             label="cov_share (2·Cov(X,Z)/Var(log eta))", lw=1)
    ax2.set_ylabel("cov_share")

    ax.set_ylim(0, 1.05)
    ax.set_ylabel("share (within Var(X)+Var(Z))")
    ax.set_xticks(bar_x)
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_title("Variance decomposition: log A_i,θ vs −log CWS_i (Stage-1 uniform-intensity)")

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    fig.legend(
        h1 + h2,
        l1 + l2,
        loc="lower center",
        ncol=3,
        fontsize=8,
        framealpha=0.9,
        bbox_to_anchor=(0.5, -0.02),
    )

    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(FIG_BAR, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_scatter(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(3, 3, figsize=(11, 10), sharex=True, sharey=True)
    for i, roi in enumerate(ROI_ORDER):
        for j, d in enumerate(DIRECTION_ORDER):
            ax = axes[i, j]
            sub = df[(df["roi_id"] == roi) & (df["direction_deg"] == d)]
            if len(sub) == 0:
                ax.set_visible(False)
                continue
            ax.scatter(sub["log_A"], sub["neg_log_CWS"],
                       s=10, alpha=0.5, color=DIR_COLORS[d])
            r = pearsonr(sub["log_A"], sub["neg_log_CWS"])[0]
            ax.set_title(f"{ROI_LABEL[roi]} | {d}°  n={len(sub)}  r={r:.2f}", fontsize=9)
            if i == 2:
                ax.set_xlabel("log A_i,θ (urban exposure)")
            if j == 0:
                ax.set_ylabel("−log CWS_i (structural vulnerability)")
            ax.grid(alpha=0.3)
    fig.suptitle("X = log A vs Z = −log CWS, by ROI × direction", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIG_SCATTER, dpi=180)
    plt.close(fig)


def plot_panel(detail: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), sharey=True)
    for ax, d in zip(axes, DIRECTION_ORDER):
        sub = detail[detail["direction_deg"] == d].set_index("roi_id").reindex(ROI_ORDER)
        x = np.arange(len(sub))
        ax.bar(x, sub["share_exposure"], 0.7, color="#4c78a8", label="share_exposure")
        ax.bar(x, sub["share_structure"], 0.7, bottom=sub["share_exposure"],
               color="#f58518", label="share_structure")
        for xi, cv in zip(x, sub["cov_share"]):
            ax.text(xi, 1.02, f"cov_share={cv:+.2f}", ha="center", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels([ROI_LABEL[r] for r in sub.index])
        ax.set_title(f"{d}°")
        ax.set_ylim(0, 1.15)
        if d == DIRECTION_ORDER[0]:
            ax.set_ylabel("Variance share")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=2,
        fontsize=9,
        framealpha=0.9,
        bbox_to_anchor=(0.5, -0.02),
    )
    fig.suptitle("Variance shares of log η by direction (within Var(X)+Var(Z))")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(FIG_PANEL, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    df = load_filtered()
    print("\n[counts] valid trees per ROI × direction:")
    counts = df.groupby(["roi_id", "direction_deg"]).size().unstack(fill_value=0)
    print(counts)

    detail = build_detail(df)
    summary = build_summary(df)

    # checks
    print("\n[check] detail var identity residual (max |Var(Y) - (Var(X)+Var(Z)+2Cov)|):",
          detail["var_identity_resid"].abs().max())
    print("[check] detail share_exposure + share_structure (should be 1):",
          (detail["share_exposure"] + detail["share_structure"]).round(10).unique())
    print("[check] summary share_exposure + share_structure (should be 1):",
          (summary["share_exposure"] + summary["share_structure"]).round(10).unique())

    detail.to_csv(OUT_DETAIL_CSV, index=False)
    summary.to_csv(OUT_SUMMARY_CSV, index=False)

    plot_bar(detail, summary)
    plot_scatter(df)
    plot_panel(detail)

    print("\n[outputs]")
    for p in [OUT_DETAIL_CSV, OUT_SUMMARY_CSV, FIG_BAR, FIG_SCATTER, FIG_PANEL]:
        print(f"  {'OK ' if p.exists() else 'MISSING '} {p}")

    print("\n[detail]")
    print(detail.to_string(index=False))
    print("\n[summary]")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
