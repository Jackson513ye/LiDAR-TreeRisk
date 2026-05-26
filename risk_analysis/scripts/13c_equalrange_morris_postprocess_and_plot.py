"""Step 13c — Equal-range Morris post-process and plots, plus Step 12 vs Step 13
ranking comparison.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from SALib.analyze.morris import analyze as morris_analyze

PROJECT_ROOT = Path("/Volumes/Elements/thesis_data")
TABLES_DIR = PROJECT_ROOT / "risk_analysis/tables"
FIGURES_DIR = PROJECT_ROOT / "risk_analysis/figures"

EVAL_CWS_CSV = TABLES_DIR / "morris13_equalrange_evaluation_cws.csv"
EXPOSURE_CSV = TABLES_DIR / "tree_directional_exposure.csv"
SAMPLE_CSV   = TABLES_DIR / "morris_sample_60_trees.csv"

STEP12_RANK = TABLES_DIR / "morris60_ranking.csv"

OUT_LONG          = TABLES_DIR / "morris13_equalrange_evaluations_long.csv"
OUT_INVALID_TRAJ  = TABLES_DIR / "morris13_equalrange_invalid_trajectory_summary.csv"
OUT_EE            = TABLES_DIR / "morris13_equalrange_elementary_effects.csv"
OUT_RANK          = TABLES_DIR / "morris13_equalrange_ranking.csv"
OUT_RANK_ROI      = TABLES_DIR / "morris13_equalrange_ranking_by_roi.csv"
OUT_RANK_FMODE    = TABLES_DIR / "morris13_equalrange_ranking_by_failure_mode.csv"
OUT_COMPARE       = TABLES_DIR / "morris13_vs_step12_ranking_comparison.csv"
OUT_INTERPRET     = TABLES_DIR / "morris13_equalrange_interpretation_summary.csv"

FIG_RANK         = FIGURES_DIR / "morris13_equalrange_eta_mu_star_ranking.png"
FIG_CWS_RANK     = FIGURES_DIR / "morris13_equalrange_cws_mu_star_ranking.png"
FIG_SCATTER      = FIGURES_DIR / "morris13_equalrange_eta_mu_star_sigma_scatter.png"
FIG_HEATMAP_ROI  = FIGURES_DIR / "morris13_equalrange_roi_normalized_mu_star_heatmap.png"
FIG_HEATMAP_FM   = FIGURES_DIR / "morris13_equalrange_failure_mode_mu_star_heatmap.png"
FIG_COMPARE      = FIGURES_DIR / "morris13_vs_step12_eta_rank_comparison.png"

PARAM_NAMES = [
    "m_DBH", "m_MOR", "m_root", "lambda_A",
    "m_cr_width", "m_cr_depth", "m_tree_ht",
]
PARAM_BOUNDS = [[0.90, 1.10]] * len(PARAM_NAMES)
PARAM_COLORS = {
    "m_DBH":      "#4c78a8",
    "m_MOR":      "#f58518",
    "m_root":     "#54a24b",
    "lambda_A":   "#b279a2",
    "m_cr_width": "#e377c2",
    "m_cr_depth": "#17becf",
    "m_tree_ht":  "#bcbd22",
}
ROI_ORDER = ["roi1", "roi2", "roi3"]
ROI_LABEL = {"roi1": "ROI 1", "roi2": "ROI 2", "roi3": "ROI 3"}
FMODE_ORDER = ["breakage", "overturning"]
NUM_LEVELS = 6
U_REF = 15.29


def load_long() -> pd.DataFrame:
    ev = pd.read_csv(EVAL_CWS_CSV)
    exp = pd.read_csv(EXPOSURE_CSV)
    exp = exp[exp["valid_cfd_sample"] == True]
    A = exp.pivot_table(index=["roi_id", "tree_id"], columns="direction_deg",
                        values="A_i_theta", aggfunc="first")
    A.columns = [f"A_{int(c)}" for c in A.columns]
    A = A.reset_index()
    df = ev.merge(A, on=["roi_id", "tree_id"], how="left")

    a_cols = ["A_220", "A_260", "A_300"]
    for c in a_cols:
        if c not in df.columns:
            df[c] = np.nan
    for d, c in zip([220, 260, 300], a_cols):
        df[f"A_{d}_perturbed"] = df["lambda_A"] * df[c]
        df[f"U_h_{d}"] = df[f"A_{d}_perturbed"] * U_REF
        df[f"eta_{d}"] = np.where(
            df["valid_eval"] & (df["CWS_min"] > 0),
            df[f"U_h_{d}"] / df["CWS_min"],
            np.nan,
        )
    df["eta_max_mean"] = df[[f"eta_{d}" for d in (220, 260, 300)]].max(axis=1, skipna=True)

    sample = pd.read_csv(SAMPLE_CSV)[["roi_id", "tree_id", "failure_mode"]]
    sample = sample.rename(columns={"failure_mode": "baseline_failure_mode"})
    df = df.merge(sample, on=["roi_id", "tree_id"], how="left")
    return df


def compute_invalid_traj_summary(long: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (roi, tid), g in long.groupby(["roi_id", "tree_id"], sort=False):
        bm = g["baseline_failure_mode"].iloc[0]
        traj_valid = g.groupby("trajectory_id")["valid_eval"].all()
        rows.append(dict(
            roi_id=roi, tree_id=int(tid), baseline_failure_mode=bm,
            n_trajectory=int(len(traj_valid)),
            n_trajectory_dropped=int((~traj_valid).sum()),
            n_eval=int(len(g)),
            n_eval_invalid=int((~g["valid_eval"]).sum()),
        ))
    return pd.DataFrame(rows)


def compute_ee(long: pd.DataFrame) -> pd.DataFrame:
    problem = {"num_vars": len(PARAM_NAMES), "names": PARAM_NAMES, "bounds": PARAM_BOUNDS}
    rows = []
    for (roi, tid), g in long.groupby(["roi_id", "tree_id"], sort=False):
        bm = g["baseline_failure_mode"].iloc[0]
        g = g.sort_values("eval_id").reset_index(drop=True)
        traj_valid = g.groupby("trajectory_id")["valid_eval"].all()
        keep = traj_valid.index[traj_valid].tolist()
        g_keep = g[g["trajectory_id"].isin(keep)].copy()
        n_traj_kept = len(keep)
        if n_traj_kept == 0:
            continue
        X = g_keep[PARAM_NAMES].to_numpy()
        for output in ["CWS_min", "eta_max_mean"]:
            Y = g_keep[output].to_numpy(dtype=float)
            if np.any(~np.isfinite(Y)):
                continue
            try:
                res = morris_analyze(problem, X, Y, num_levels=NUM_LEVELS, print_to_console=False)
            except Exception as exc:
                print(f"[warn] analyze failed for {roi}/{tid}/{output}: {exc}")
                continue
            for j, p in enumerate(PARAM_NAMES):
                rows.append(dict(
                    roi_id=roi, tree_id=int(tid),
                    baseline_failure_mode=bm,
                    output=output, parameter=p,
                    mu=float(res["mu"][j]),
                    mu_star=float(res["mu_star"][j]),
                    sigma=float(res["sigma"][j]),
                    n_trajectory=n_traj_kept,
                ))
    return pd.DataFrame(rows)


def build_ranking(ee: pd.DataFrame) -> pd.DataFrame:
    out = (ee.groupby(["output", "parameter"])["mu_star"]
           .agg(mean="mean", median="median",
                q25=lambda x: x.quantile(0.25),
                q75=lambda x: x.quantile(0.75), n="count")
           .reset_index())
    out["sigma_mean"] = ee.groupby(["output", "parameter"])["sigma"].mean().values
    out["rank"] = out.groupby("output")["mean"].rank(ascending=False, method="dense").astype(int)
    return out.sort_values(["output", "rank"]).reset_index(drop=True)


def build_ranking_by(ee: pd.DataFrame, by_col: str) -> pd.DataFrame:
    out = (ee.groupby([by_col, "output", "parameter"])["mu_star"]
           .agg(mean="mean", median="median", n="count").reset_index())
    out["sigma_mean"] = ee.groupby([by_col, "output", "parameter"])["sigma"].mean().values
    out["rank"] = (out.groupby([by_col, "output"])["mean"]
                   .rank(ascending=False, method="dense").astype(int))
    return out.sort_values(["output", by_col, "rank"]).reset_index(drop=True)


# --- plots -----------------------------------------------------------------
def plot_ranking(ranking: pd.DataFrame, output: str, fig_path: Path, title_suffix: str) -> None:
    sub = ranking[ranking["output"] == output].sort_values("mean", ascending=False).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    x = np.arange(len(sub))
    means = sub["mean"].to_numpy()
    q75 = sub["q75"].to_numpy()
    q25 = sub["q25"].to_numpy()
    ax.bar(x, means,
           color=[PARAM_COLORS[p] for p in sub["parameter"]],
           edgecolor="black", linewidth=0.5)
    yerr_lo = np.clip(means - q25, 0, None)
    yerr_hi = np.clip(q75 - means, 0, None)
    ax.errorbar(x, means, yerr=[yerr_lo, yerr_hi],
                fmt="none", ecolor="black", capsize=4, lw=1,
                label=r"IQR of per-tree $\mu^*$ (q25–q75 across 60 trees)")
    ax.set_xticks(x); ax.set_xticklabels(sub["parameter"], fontsize=10, rotation=20)
    ax.set_ylabel(r"$\mu^*$ (mean across 60 trees)")
    ax.set_title(f"Equal-range Morris {output} — parameter ranking\n{title_suffix}")
    ax.grid(axis="y", alpha=0.3)
    top = float(np.nanmax(q75)) if len(q75) else 0.0
    ax.set_ylim(0, top * 1.08 if top > 0 else 1.0)
    # Per user request: do NOT draw value labels inside the axes (they kept
    # overlapping the IQR whiskers). Instead emit a clean side caption listing
    # the numeric values, so they can be placed onto the figure manually.
    label_lines = [f"{p}: {m:.3g}" for p, m in zip(sub["parameter"], means)]
    fig.text(0.995, 0.5, "mean μ* (across 60 trees)\n" + "\n".join(label_lines),
             ha="left", va="center", fontsize=9,
             family="monospace",
             bbox=dict(facecolor="white", edgecolor="black", lw=0.5, pad=4))
    ax.legend(loc="upper right", fontsize=8, framealpha=0.9)
    fig.tight_layout(); fig.savefig(fig_path, dpi=180, bbox_inches="tight"); plt.close(fig)


def plot_mu_sigma_scatter(ee: pd.DataFrame, fig_path: Path) -> None:
    sub = ee[ee["output"] == "eta_max_mean"]
    fig, ax = plt.subplots(figsize=(8, 6.2))
    roi_markers = {"roi1": "o", "roi2": "s", "roi3": "^"}
    for p in PARAM_NAMES:
        sp = sub[sub["parameter"] == p]
        for roi in ROI_ORDER:
            srp = sp[sp["roi_id"] == roi]
            ax.scatter(srp["mu_star"], srp["sigma"],
                       color=PARAM_COLORS[p], marker=roi_markers[roi],
                       edgecolors="black", linewidths=0.4, s=55, alpha=0.8)
    from matplotlib.lines import Line2D
    param_handles = [Line2D([0], [0], marker="o", color="w",
                            markerfacecolor=PARAM_COLORS[p],
                            markeredgecolor="black", markersize=9, label=p)
                     for p in PARAM_NAMES]
    roi_handles = [Line2D([0], [0], marker=roi_markers[r], color="w",
                          markerfacecolor="lightgrey", markeredgecolor="black",
                          markersize=9, label=ROI_LABEL[r]) for r in ROI_ORDER]
    leg1 = ax.legend(handles=param_handles, title="parameter",
                     loc="upper left", fontsize=8, framealpha=0.9)
    ax.add_artist(leg1)
    ax.legend(handles=roi_handles, title="ROI",
              loc="lower right", fontsize=9, framealpha=0.9)
    lim = max(sub["mu_star"].max(), sub["sigma"].max()) * 1.05
    ax.plot([0, lim], [0, lim], color="grey", lw=0.6, ls="--")
    ax.set_xlabel(r"$\mu^*$ (mean absolute EE on $\eta_{max}^{mean}$)")
    ax.set_ylabel(r"$\sigma$ (EE std on $\eta_{max}^{mean}$)")
    ax.set_title("Equal-range Morris — μ* vs σ per (tree, parameter)")
    ax.grid(alpha=0.3); fig.tight_layout()
    fig.savefig(fig_path, dpi=180, bbox_inches="tight"); plt.close(fig)


def _heatmap(mat: pd.DataFrame, raw_mat: pd.DataFrame, row_labels: list,
             title: str, cbar_label: str, fig_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 3.6))
    im = ax.imshow(mat.values, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(PARAM_NAMES)))
    ax.set_xticklabels(PARAM_NAMES, rotation=20, ha="right")
    ax.set_yticks(range(len(row_labels))); ax.set_yticklabels(row_labels)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat.values[i, j]; raw = raw_mat.values[i, j]
            ax.text(j, i, f"{v:.2f}\n({raw:.3g})",
                    ha="center", va="center",
                    color="white" if v > 0.5 else "black", fontsize=8)
    ax.set_title(title); fig.colorbar(im, ax=ax, label=cbar_label)
    fig.tight_layout(); fig.savefig(fig_path, dpi=180, bbox_inches="tight"); plt.close(fig)


def plot_roi_heatmap(by_roi: pd.DataFrame, fig_path: Path) -> None:
    sub = by_roi[by_roi["output"] == "eta_max_mean"]
    mat = sub.pivot_table(index="roi_id", columns="parameter", values="mean")
    mat = mat.reindex(index=ROI_ORDER, columns=PARAM_NAMES)
    norm = mat.div(mat.sum(axis=1), axis=0)
    _heatmap(norm, mat, [ROI_LABEL[r] for r in ROI_ORDER],
             "Equal-range Morris μ* on η_max_mean — row-normalised by ROI\n"
             "(value = share of ROI's μ* sum; in parentheses = raw μ*)",
             "row-normalised μ*", fig_path)


def plot_fmode_heatmap(by_fm: pd.DataFrame, fig_path: Path) -> None:
    sub = by_fm[by_fm["output"] == "eta_max_mean"]
    rows = [m for m in FMODE_ORDER if m in sub["baseline_failure_mode"].unique()]
    mat = sub.pivot_table(index="baseline_failure_mode", columns="parameter", values="mean")
    mat = mat.reindex(index=rows, columns=PARAM_NAMES)
    norm = mat.div(mat.sum(axis=1), axis=0)
    _heatmap(norm, mat, rows,
             "Equal-range Morris μ* on η_max_mean — row-normalised by baseline failure mode\n"
             "(value = share of mode's μ* sum; in parentheses = raw μ*)",
             "row-normalised μ*", fig_path)


def build_compare(rank13: pd.DataFrame):
    if not STEP12_RANK.exists():
        return None
    rank12 = pd.read_csv(STEP12_RANK)
    rank12 = rank12[["output", "parameter", "mean", "rank"]].rename(
        columns={"mean": "step12_mu_star_mean", "rank": "step12_rank"}
    )
    r13 = rank13[["output", "parameter", "mean", "rank"]].rename(
        columns={"mean": "step13_equalrange_mu_star_mean", "rank": "step13_equalrange_rank"}
    )
    cmp = r13.merge(rank12, on=["output", "parameter"], how="left")
    cmp["rank_change"] = cmp["step12_rank"] - cmp["step13_equalrange_rank"]

    def note(row):
        p = row["parameter"]; rc = row["rank_change"]
        if pd.isna(row["step12_rank"]):
            return f"{p} not present in Step 12 (geometry-only diagnostic param)"
        if rc == 0:
            return f"{p} keeps Step 12 rank"
        if rc > 0:
            return f"{p} climbs by {int(rc)} when ranges are equalised"
        return f"{p} drops by {int(-rc)} when ranges are equalised"

    cmp["interpretation_note"] = cmp.apply(note, axis=1)
    return cmp.sort_values(["output", "step13_equalrange_rank"]).reset_index(drop=True)


def plot_compare(cmp: pd.DataFrame, fig_path: Path) -> None:
    sub = cmp[cmp["output"] == "eta_max_mean"].copy()
    # Split: parameters present in BOTH designs vs equal-range only
    shared = sub[sub["step12_mu_star_mean"].notna()].copy().sort_values("step13_equalrange_rank")
    only13 = sub[sub["step12_mu_star_mean"].isna()].copy().sort_values("step13_equalrange_rank")

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8),
                             gridspec_kw={"width_ratios": [len(shared), max(len(only13), 1)]})
    ax1, ax2 = axes

    # ---- left panel: shared parameters, grouped bars ----
    params_s = shared["parameter"].tolist()
    x = np.arange(len(params_s))
    width = 0.4
    s12 = shared["step12_mu_star_mean"].to_numpy()
    s13 = shared["step13_equalrange_mu_star_mean"].to_numpy()
    ax1.bar(x - width / 2, s12, width,
            label="Heterogeneous-range Morris (parameter-specific plausible ranges)",
            color="#4c78a8", edgecolor="black", lw=0.4)
    ax1.bar(x + width / 2, s13, width,
            label="Equal-range Morris (all parameters in [0.90, 1.10])",
            color="#f58518", edgecolor="black", lw=0.4)
    ax1.set_xticks(x); ax1.set_xticklabels(params_s, rotation=20, ha="right")
    ax1.set_ylabel(r"$\mu^*$ on $\eta_{max}^{mean}$ (mean across 60 trees)")
    ax1.set_title("Shared parameters (both designs)")
    ax1.grid(axis="y", alpha=0.3)
    top1 = float(np.nanmax(np.concatenate([s12, s13]))) if len(s12) else 0.0
    ax1.set_ylim(0, top1 * 1.15 if top1 > 0 else 1)
    for xi, v in zip(x - width / 2, s12):
        ax1.text(xi, top1 * 0.012, f"{v:.3g}", ha="center", va="bottom", fontsize=8,
                 bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=1.2))
    for xi, v in zip(x + width / 2, s13):
        ax1.text(xi, top1 * 0.012, f"{v:.3g}", ha="center", va="bottom", fontsize=8,
                 bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=1.2))
    ax1.legend(loc="upper right", fontsize=8, framealpha=0.9)

    # ---- right panel: equal-range-only geometry params ----
    params_o = only13["parameter"].tolist()
    x2 = np.arange(len(params_o))
    s13o = only13["step13_equalrange_mu_star_mean"].to_numpy()
    ax2.bar(x2, s13o, width * 1.6,
            color="#f58518", edgecolor="black", lw=0.4,
            label="Equal-range Morris (geometry-only diagnostic params)")
    ax2.set_xticks(x2); ax2.set_xticklabels(params_o, rotation=20, ha="right")
    ax2.set_title("Geometry parameters\n(not in heterogeneous-range design)")
    ax2.grid(axis="y", alpha=0.3)
    top2 = float(np.nanmax(s13o)) if len(s13o) else 0.0
    ax2.set_ylim(0, max(top1, top2) * 1.15 if max(top1, top2) > 0 else 1)
    for xi, v in zip(x2, s13o):
        ax2.text(xi, max(top1, top2) * 0.012, f"{v:.3g}", ha="center", va="bottom", fontsize=8,
                 bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=1.2))
    ax2.legend(loc="upper right", fontsize=8, framealpha=0.9)

    fig.suptitle("Heterogeneous-range vs equal-range Morris — η_max_mean", fontsize=12)
    fig.tight_layout(); fig.savefig(fig_path, dpi=180, bbox_inches="tight"); plt.close(fig)


# ---------------------------------------------------------------------------
def build_interpretation(ranking: pd.DataFrame, by_fm: pd.DataFrame) -> pd.DataFrame:
    """One row per (output, parameter) summarising rank + a short note."""
    rows = []
    for output in ["CWS_min", "eta_max_mean"]:
        sub = ranking[ranking["output"] == output].sort_values("rank")
        for _, r in sub.iterrows():
            p = r["parameter"]
            mu = float(r["mean"])
            rk = int(r["rank"])
            note = ""
            if p == "lambda_A" and output == "CWS_min":
                note = f"λ_A self-check: should be ≈0 (μ*_mean={mu:.3e})"
            elif p == "m_MOR":
                brk = by_fm[(by_fm["output"] == output) &
                            (by_fm["parameter"] == "m_MOR") &
                            (by_fm["baseline_failure_mode"] == "breakage")]
                ovt = by_fm[(by_fm["output"] == output) &
                            (by_fm["parameter"] == "m_MOR") &
                            (by_fm["baseline_failure_mode"] == "overturning")]
                mu_b = float(brk["mean"].iloc[0]) if len(brk) else float("nan")
                mu_o = float(ovt["mean"].iloc[0]) if len(ovt) else float("nan")
                ratio = mu_b / mu_o if mu_o and np.isfinite(mu_o) and mu_o > 0 else float("inf")
                note = (f"breakage μ*={mu_b:.3e}, overturning μ*={mu_o:.3e}, "
                        f"breakage/overturning ratio={ratio:.1f}")
            elif p == "m_root":
                brk = by_fm[(by_fm["output"] == output) &
                            (by_fm["parameter"] == "m_root") &
                            (by_fm["baseline_failure_mode"] == "breakage")]
                ovt = by_fm[(by_fm["output"] == output) &
                            (by_fm["parameter"] == "m_root") &
                            (by_fm["baseline_failure_mode"] == "overturning")]
                mu_b = float(brk["mean"].iloc[0]) if len(brk) else float("nan")
                mu_o = float(ovt["mean"].iloc[0]) if len(ovt) else float("nan")
                note = f"breakage μ*={mu_b:.3e}, overturning μ*={mu_o:.3e}"
            else:
                note = "ranked under equal relative range [0.90, 1.10]"
            rows.append(dict(output=output, parameter=p,
                             mean_mu_star=mu, rank=rk,
                             interpretation_note=note))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    long = load_long()
    long.to_csv(OUT_LONG, index=False)
    print(f"[long] rows: {len(long)}  valid_eval: {long['valid_eval'].sum()}")

    inv = compute_invalid_traj_summary(long)
    inv.to_csv(OUT_INVALID_TRAJ, index=False)
    print(f"[invalid] trees with ≥1 dropped trajectory: "
          f"{(inv['n_trajectory_dropped'] > 0).sum()}; "
          f"total dropped trajectories: {int(inv['n_trajectory_dropped'].sum())}")

    ee = compute_ee(long)
    ee.to_csv(OUT_EE, index=False)
    print(f"[ee] rows: {len(ee)}  unique trees: {ee['tree_id'].nunique()}")

    ranking = build_ranking(ee); ranking.to_csv(OUT_RANK, index=False)
    by_roi = build_ranking_by(ee, "roi_id"); by_roi.to_csv(OUT_RANK_ROI, index=False)
    by_fm  = build_ranking_by(ee, "baseline_failure_mode"); by_fm.to_csv(OUT_RANK_FMODE, index=False)

    print("\n[ranking — global mean μ*]")
    print(ranking.to_string(index=False))
    print("\n[ranking — by ROI, eta_max_mean]")
    print(by_roi[by_roi["output"] == "eta_max_mean"].to_string(index=False))
    print("\n[ranking — by baseline failure mode, eta_max_mean]")
    print(by_fm[by_fm["output"] == "eta_max_mean"].to_string(index=False))

    cws_self = ranking[(ranking["output"] == "CWS_min") & (ranking["parameter"] == "lambda_A")]
    print(f"\n[self-check] CWS_min sensitivity to lambda_A μ*_mean = "
          f"{cws_self['mean'].iloc[0]:.3e}  (expect ≈ 0)")

    cmp = build_compare(ranking)
    if cmp is not None:
        cmp.to_csv(OUT_COMPARE, index=False)
        print("\n[compare — Step 12 vs Step 13, eta_max_mean]")
        print(cmp[cmp["output"] == "eta_max_mean"].to_string(index=False))
    else:
        print("\n[compare] Step 12 ranking (morris60_ranking.csv) not found — skipping comparison (Step 12 deprecated).")

    interp = build_interpretation(ranking, by_fm)
    interp.to_csv(OUT_INTERPRET, index=False)
    print("\n[interpretation summary]")
    print(interp.to_string(index=False))

    plot_ranking(ranking, "eta_max_mean", FIG_RANK,
                 "Y2 = η_max_mean (equal-range diagnostic, 60 trees)")
    plot_ranking(ranking, "CWS_min", FIG_CWS_RANK,
                 "Y1 = CWS_min  (λ_A self-check should be ≈ 0)")
    plot_mu_sigma_scatter(ee, FIG_SCATTER)
    plot_roi_heatmap(by_roi, FIG_HEATMAP_ROI)
    plot_fmode_heatmap(by_fm, FIG_HEATMAP_FM)
    if cmp is not None:
        plot_compare(cmp, FIG_COMPARE)

    print("\n[outputs]")
    out_paths = [OUT_LONG, OUT_INVALID_TRAJ, OUT_EE, OUT_RANK, OUT_RANK_ROI,
                 OUT_RANK_FMODE, OUT_INTERPRET,
                 FIG_RANK, FIG_CWS_RANK, FIG_SCATTER,
                 FIG_HEATMAP_ROI, FIG_HEATMAP_FM]
    if cmp is not None:
        out_paths += [OUT_COMPARE, FIG_COMPARE]
    for p in out_paths:
        print(f"  {'OK ' if p.exists() else 'MISSING '} {p}")


if __name__ == "__main__":
    main()
