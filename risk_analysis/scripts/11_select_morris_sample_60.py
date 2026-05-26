"""Step 11 (redesign) — Stratified selection of 60 trees (3 ROIs x 20) for
Morris GSA, with a baseline breakage-failure-mode coverage quota.

Workflow per ROI:
1. Mutually exclusive category fill in priority order (high_near 7 →
   direction_sensitive 4 → high_exposure_low_risk 4 → small_dbh_sensitive 3 →
   representative_low 2). Within each category, criterion sort then
   point_count tiebreak. DBH=5 cm trees excluded by default.
2. After fill, count selected breakage trees; if below the ROI quota
   (roi1≥2, roi2≥3, roi3≥2), iteratively replace overturning-controlled
   trees from the most-replaceable category outward. Inserted breakage
   trees keep the morris_category of the tree they replace.
3. Audit + plot.
"""
from __future__ import annotations

import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path("/Volumes/Elements/thesis_data")
TABLES_DIR = PROJECT_ROOT / "risk_analysis/tables"
FIGURES_DIR = PROJECT_ROOT / "risk_analysis/figures"
SATPP_DIR = PROJECT_ROOT / "SaT/satpp_output"

SUMMARY_CSV = TABLES_DIR / "tree_risk_meanwind_summary.csv"
GUST_CSV = TABLES_DIR / "tree_risk_gust_summary.csv"
EXPOSURE_CSV = TABLES_DIR / "tree_directional_exposure.csv"
CWS_CSV = TABLES_DIR / "tree_cws_2H.csv"

OUT_POOL_CSV = TABLES_DIR / "morris_candidate_pool.csv"
OUT_SAMPLE_CSV = TABLES_DIR / "morris_sample_60_trees.csv"
OUT_COMP_CSV = TABLES_DIR / "morris_sample_composition_60.csv"
OUT_FMODE_CSV = TABLES_DIR / "morris_failure_mode_coverage_60.csv"
FIG_SCATTER = FIGURES_DIR / "morris60_sample_eta_vs_cws.png"
FIG_PCNT = FIGURES_DIR / "morris60_sample_point_count_by_category.png"
FIG_FMODE = FIGURES_DIR / "morris60_failure_mode_by_roi.png"

ROI_ORDER = ["roi1", "roi2", "roi3"]
ROI_LABEL = {"roi1": "ROI 1", "roi2": "ROI 2", "roi3": "ROI 3"}

CATEGORY_TARGETS = {
    "omnidirectional_or_top_eta": 7,
    "direction_sensitive": 4,
    "gust_sensitive": 4,
    "small_dbh_sensitive": 3,
    "representative_robust_low": 2,
}
CATEGORY_ORDER = list(CATEGORY_TARGETS.keys())
# replacement priority — most replaceable first
REPLACE_PRIORITY = [
    "representative_robust_low",
    "small_dbh_sensitive",
    "direction_sensitive",
    "gust_sensitive",
    "omnidirectional_or_top_eta",
]
BREAKAGE_QUOTA = {"roi1": 2, "roi2": 3, "roi3": 2}

CATEGORY_COLORS = {
    "omnidirectional_or_top_eta": "#d62728",
    "direction_sensitive": "#ff7f0e",
    "gust_sensitive": "#9467bd",
    "small_dbh_sensitive": "#2ca02c",
    "representative_robust_low": "#7f7f7f",
}
FMODE_COLORS = {"breakage": "#e15759", "overturning": "#4e79a7"}

PLY_NAME_RE = re.compile(r"^tree_(\d+)_")


# ---------------------------------------------------------------------------
def _read_ply_vertex_count(path: Path) -> int | None:
    try:
        with open(path, "rb") as f:
            if f.readline().strip() != b"ply":
                return None
            for _ in range(200):
                line = f.readline()
                if not line:
                    return None
                s = line.decode("ascii", errors="ignore").strip()
                if s.startswith("element vertex"):
                    parts = s.split()
                    if len(parts) >= 3:
                        try:
                            return int(parts[2])
                        except ValueError:
                            return None
                if s == "end_header":
                    return None
    except OSError:
        return None
    return None


def index_pointclouds() -> pd.DataFrame:
    rows = []
    for roi in ROI_ORDER:
        d = SATPP_DIR / roi / "individual_trees"
        if not d.exists():
            continue
        files = sorted(d.glob("*.ply"))
        print(f"[ply] {roi}: {len(files)} ply files")
        for p in files:
            m = PLY_NAME_RE.match(p.name)
            if not m:
                continue
            tid = int(m.group(1))
            n = _read_ply_vertex_count(p)
            rows.append(dict(roi_id=roi, tree_id=tid, point_count=n,
                             pointcloud_path=str(p)))
    df = pd.DataFrame(rows)
    df = (
        df.sort_values("point_count", ascending=False, na_position="last")
        .drop_duplicates(["roi_id", "tree_id"], keep="first")
        .reset_index(drop=True)
    )
    return df


# ---------------------------------------------------------------------------
def build_candidate_pool() -> pd.DataFrame:
    summary = pd.read_csv(SUMMARY_CSV)
    gust = pd.read_csv(GUST_CSV)[
        ["roi_id", "tree_id", "eta_max_gust", "n_loaded_mean", "unified_label", "aggregation_valid"]
    ].rename(columns={
        "n_loaded_mean": "n_loaded_mean_gust",
        "aggregation_valid": "aggregation_valid_gust",
    })
    cws = pd.read_csv(CWS_CSV)
    exp = pd.read_csv(EXPOSURE_CSV)

    exp_v = exp[exp["valid_cfd_sample"] == True].copy()
    exp_w = exp_v.pivot_table(
        index=["roi_id", "tree_id"], columns="direction_deg",
        values="A_i_theta", aggfunc="first",
    )
    exp_w.columns = [f"A_{int(c)}" for c in exp_w.columns]
    exp_w = exp_w.reset_index()
    a_cols = [c for c in ["A_220", "A_260", "A_300"] if c in exp_w.columns]
    exp_w["valid_dirs"] = exp_w[a_cols].notna().sum(axis=1)
    exp_w["A_max"] = exp_w[a_cols].max(axis=1)
    exp_w["A_min"] = exp_w[a_cols].min(axis=1)
    exp_w["A_range"] = exp_w["A_max"] - exp_w["A_min"]

    cws_keep = cws[
        (cws["valid_cws"] == True) & (cws["filter_reason"] == "valid")
    ][["roi_id", "tree_id", "CWS_min", "dbh_5cm_flag", "failure_mode"]].copy()

    pool = summary.merge(exp_w, on=["roi_id", "tree_id"], how="left")
    # drop summary's CWS_min before merging cws_keep (avoid suffix conflicts)
    if "CWS_min" in pool.columns:
        pool = pool.drop(columns=["CWS_min"])
    pool = pool.merge(cws_keep, on=["roi_id", "tree_id"], how="inner")
    pool = pool.merge(gust, on=["roi_id", "tree_id"], how="left")
    pool = pool[pool["aggregation_valid"] == True].copy()
    pool = pool[pool["valid_dirs"] >= 2]
    pool = pool[np.isfinite(pool["CWS_min"]) & np.isfinite(pool["eta_max_mean"]) & np.isfinite(pool["eta_max_gust"])]
    # use gust-table n_loaded_mean as canonical (Step 7 final), fall back to mean-wind summary
    if "n_loaded_mean" in pool.columns:
        pool["n_loaded_mean"] = pool["n_loaded_mean_gust"].fillna(pool["n_loaded_mean"])
    else:
        pool["n_loaded_mean"] = pool["n_loaded_mean_gust"]
    pool["dbh_5cm_flag"] = pool["dbh_5cm_flag"].fillna(False).astype(bool)

    ply = index_pointclouds()
    pool = pool.merge(ply, on=["roi_id", "tree_id"], how="left")

    pct_specs = [(0.10, "p10"), (0.25, "p25"), (0.35, "p35"),
                 (0.40, "p40"), (0.60, "p60"), (0.65, "p65")]
    for q, name in pct_specs:
        pool[f"dbh_{name}"] = pool.groupby("roi_id")["dbh"].transform(lambda s, q=q: s.quantile(q))
        pool[f"ht_{name}"]  = pool.groupby("roi_id")["tree_ht"].transform(lambda s, q=q: s.quantile(q))
    return pool.reset_index(drop=True)


# ---------------------------------------------------------------------------
def _take_top(df: pd.DataFrame, n: int, sort_cols, ascending) -> pd.DataFrame:
    return df.sort_values(sort_cols, ascending=ascending).head(n)


def select_categories(roi_pool: pd.DataFrame) -> tuple[pd.DataFrame, dict, dict]:
    """Mutually exclusive category fill. Returns (selected_df, cat_map, note_map)."""
    avail = roi_pool[~roi_pool["dbh_5cm_flag"]].copy()
    sel_ids: set[int] = set()
    sel_rows: list[pd.Series] = []
    cat_map: dict[int, str] = {}
    note_map: dict[int, str] = {}

    def remaining() -> pd.DataFrame:
        return avail[~avail["tree_id"].isin(sel_ids)]

    def add(rows: pd.DataFrame, cat: str, note: str):
        for _, r in rows.iterrows():
            tid = int(r["tree_id"])
            if tid in sel_ids:
                continue
            sel_ids.add(tid)
            sel_rows.append(r)
            cat_map[tid] = cat
            note_map[tid] = note

    # 1. omnidirectional_or_top_eta — first Omnidirectionally-loaded by eta_max_mean desc;
    #    if <7, fill by next highest eta_max_mean among remaining trees
    cat = "omnidirectional_or_top_eta"
    target = CATEGORY_TARGETS[cat]
    rem = remaining()
    omni = rem[rem["unified_label"] == "Omnidirectionally-loaded"]
    pick = _take_top(omni, target, ["eta_max_mean", "point_count"], [False, False])
    add(pick, cat, "Omnidirectionally-loaded, top eta_max_mean")
    short = target - len(pick)
    if short > 0:
        extra = _take_top(remaining(), short,
                          ["eta_max_mean", "point_count"], [False, False])
        add(extra, cat, "top eta_max_mean (Omnidirectionally-loaded pool exhausted)")

    # 2. direction_sensitive — first Directionally-loaded by eta_range_mean desc;
    #    if <4, fill by highest eta_range_mean among remaining trees
    cat = "direction_sensitive"
    target = CATEGORY_TARGETS[cat]
    dirsens = remaining()[remaining()["unified_label"] == "Directionally-loaded"]
    pick = _take_top(dirsens, target, ["eta_range_mean", "point_count"], [False, False])
    add(pick, cat, "Directionally-loaded, top eta_range_mean")
    short = target - len(pick)
    if short > 0:
        extra = _take_top(remaining(), short,
                          ["eta_range_mean", "point_count"], [False, False])
        add(extra, cat, "top eta_range_mean (Directionally-loaded pool exhausted)")

    # 3. gust_sensitive — first Gust-sensitive by eta_max_gust desc;
    #    if <4, fill by largest (eta_max_gust - eta_max_mean) among remaining trees
    cat = "gust_sensitive"
    target = CATEGORY_TARGETS[cat]
    gusts = remaining()[remaining()["unified_label"] == "Gust-sensitive"]
    pick = _take_top(gusts, target, ["eta_max_gust", "point_count"], [False, False])
    add(pick, cat, "Gust-sensitive, top eta_max_gust")
    short = target - len(pick)
    if short > 0:
        rem2 = remaining().copy()
        rem2["gust_uplift"] = rem2["eta_max_gust"] - rem2["eta_max_mean"]
        extra = _take_top(rem2, short, ["gust_uplift", "point_count"], [False, False])
        add(extra, cat, "top (eta_max_gust - eta_max_mean) (Gust-sensitive pool exhausted)")

    # 4. small_dbh_sensitive — ROI P10-P25 DBH, excluding DBH=5; sort by eta_max_gust desc, then point_count desc
    cat = "small_dbh_sensitive"
    target = CATEGORY_TARGETS[cat]
    rem = remaining()
    if not rem.empty:
        p10 = rem["dbh_p10"].iloc[0]
        p25 = rem["dbh_p25"].iloc[0]
        pool_f = rem[(rem["dbh"].between(p10, p25)) & (rem["dbh"] > 5)]
        pick = _take_top(pool_f, target,
                         ["eta_max_gust", "point_count"], [False, False])
        add(pick, cat, f"DBH P10-P25 [{p10:.0f},{p25:.0f}], !=5 cm, top eta_max_gust")
        short = target - len(pick)
        if short > 0:
            rem2 = remaining()
            pool2 = rem2[(rem2["dbh"] <= rem2["dbh_p25"].iloc[0]) & (rem2["dbh"] > 5)]
            extra = _take_top(pool2, short,
                              ["eta_max_gust", "point_count"], [False, False])
            add(extra, cat, "DBH <= P25, !=5 cm (P10-P25 expanded), top eta_max_gust")

    # 5. representative_robust_low — Robust-low and DBH/ht in ROI P40-P60; sort by point_count desc
    cat = "representative_robust_low"
    target = CATEGORY_TARGETS[cat]
    rem = remaining()
    if not rem.empty:
        d40, d60 = rem["dbh_p40"].iloc[0], rem["dbh_p60"].iloc[0]
        h40, h60 = rem["ht_p40"].iloc[0], rem["ht_p60"].iloc[0]
        pool_f = rem[
            (rem["unified_label"] == "Robust-low")
            & (rem["dbh"].between(d40, d60))
            & (rem["tree_ht"].between(h40, h60))
        ]
        pick = _take_top(pool_f, target, ["point_count"], [False])
        add(pick, cat, "Robust-low + DBH P40-P60 + ht P40-P60")
        short = target - len(pick)
        if short > 0:
            rem2 = remaining()
            d35, d65 = rem2["dbh_p35"].iloc[0], rem2["dbh_p65"].iloc[0]
            h35, h65 = rem2["ht_p35"].iloc[0], rem2["ht_p65"].iloc[0]
            pool2 = rem2[
                (rem2["unified_label"] == "Robust-low")
                & (rem2["dbh"].between(d35, d65))
                & (rem2["tree_ht"].between(h35, h65))
            ]
            extra = _take_top(pool2, short, ["point_count"], [False])
            add(extra, cat, "Robust-low + DBH/ht P35-P65 (P40-P60 expanded)")
        short = target - sum(1 for c in cat_map.values() if c == cat)
        if short > 0:
            rem3 = remaining()
            pool3 = rem3[rem3["unified_label"] == "Robust-low"]
            extra = _take_top(pool3, short, ["point_count"], [False])
            add(extra, cat, "Robust-low only (DBH/ht relaxed)")

    out = pd.DataFrame(sel_rows).drop_duplicates(["roi_id", "tree_id"]).copy()
    return out, cat_map, note_map


def adjust_breakage_quota(roi: str, selected: pd.DataFrame, cat_map: dict,
                          note_map: dict, roi_pool: pd.DataFrame) -> tuple[pd.DataFrame, dict, dict, dict, dict]:
    """Enforce STRICT breakage count == quota for this ROI.
    - If selected breakage count < quota: insert breakage candidates by replacing
      overturning trees from the most-replaceable category outward.
    - If selected breakage count > quota: remove excess breakage trees from the
      most-replaceable category outward (preserving breakage in `high_near` last)
      and replace with overturning candidates.
    """
    quota = BREAKAGE_QUOTA[roi]
    quota_inserted: dict[int, bool] = {int(t): False for t in selected["tree_id"]}
    quota_capped: dict[int, bool] = {int(t): False for t in selected["tree_id"]}

    # ---- upward fill (n_break < quota) -----------------------------------
    selected_ids = set(int(t) for t in selected["tree_id"])
    breakage_pool = roi_pool[
        (roi_pool["failure_mode"] == "breakage")
        & (~roi_pool["dbh_5cm_flag"])
        & (~roi_pool["tree_id"].isin(selected_ids))
    ].sort_values(["point_count", "eta_max_mean"], ascending=[False, False])

    while True:
        n_break = (selected["failure_mode"] == "breakage").sum()
        if n_break >= quota or len(breakage_pool) == 0:
            break
        removed = False
        for cat in REPLACE_PRIORITY:
            cands = selected[
                (selected["morris_category"] == cat)
                & (selected["failure_mode"] != "breakage")
            ]
            if cands.empty:
                continue
            target_row = cands.sort_values("point_count", ascending=True).iloc[0]
            tid_remove = int(target_row["tree_id"])
            new_row = breakage_pool.iloc[0].copy()
            tid_new = int(new_row["tree_id"])

            selected = selected[selected["tree_id"] != tid_remove].copy()
            cat_inherit = cat
            new_row_df = new_row.to_frame().T
            new_row_df["morris_category"] = cat_inherit
            new_row_df["selection_note"] = "inserted to satisfy breakage quota"
            selected = pd.concat([selected, new_row_df], ignore_index=True)
            cat_map.pop(tid_remove, None)
            note_map.pop(tid_remove, None)
            cat_map[tid_new] = cat_inherit
            note_map[tid_new] = "inserted to satisfy breakage quota"
            quota_inserted.pop(tid_remove, None)
            quota_capped.pop(tid_remove, None)
            quota_inserted[tid_new] = True
            quota_capped[tid_new] = False
            breakage_pool = breakage_pool.iloc[1:]
            removed = True
            break
        if not removed:
            break

    # ---- downward cap (n_break > quota) ----------------------------------
    selected_ids = set(int(t) for t in selected["tree_id"])
    overturning_pool = roi_pool[
        (roi_pool["failure_mode"] == "overturning")
        & (~roi_pool["dbh_5cm_flag"])
        & (~roi_pool["tree_id"].isin(selected_ids))
    ].sort_values(["point_count", "eta_max_mean"], ascending=[False, False])

    while True:
        n_break = (selected["failure_mode"] == "breakage").sum()
        if n_break <= quota or len(overturning_pool) == 0:
            break
        removed = False
        for cat in REPLACE_PRIORITY:
            cands = selected[
                (selected["morris_category"] == cat)
                & (selected["failure_mode"] == "breakage")
            ]
            if cands.empty:
                continue
            target_row = cands.sort_values("point_count", ascending=True).iloc[0]
            tid_remove = int(target_row["tree_id"])
            new_row = overturning_pool.iloc[0].copy()
            tid_new = int(new_row["tree_id"])

            selected = selected[selected["tree_id"] != tid_remove].copy()
            cat_inherit = cat
            new_row_df = new_row.to_frame().T
            new_row_df["morris_category"] = cat_inherit
            new_row_df["selection_note"] = "inserted to cap breakage quota"
            selected = pd.concat([selected, new_row_df], ignore_index=True)
            cat_map.pop(tid_remove, None)
            note_map.pop(tid_remove, None)
            cat_map[tid_new] = cat_inherit
            note_map[tid_new] = "inserted to cap breakage quota"
            quota_inserted.pop(tid_remove, None)
            quota_capped.pop(tid_remove, None)
            quota_inserted[tid_new] = False
            quota_capped[tid_new] = True
            overturning_pool = overturning_pool.iloc[1:]
            removed = True
            break
        if not removed:
            break

    return selected, cat_map, note_map, quota_inserted, quota_capped


def select_for_roi(roi: str, roi_pool: pd.DataFrame) -> pd.DataFrame:
    sel, cat_map, note_map = select_categories(roi_pool)
    sel["morris_category"] = sel["tree_id"].astype(int).map(cat_map)
    sel["selection_note"] = sel["tree_id"].astype(int).map(note_map)
    sel, cat_map, note_map, quota_ins, quota_cap = adjust_breakage_quota(
        roi, sel, cat_map, note_map, roi_pool
    )
    sel["morris_category"] = sel["tree_id"].astype(int).map(cat_map)
    sel["selection_note"] = sel["tree_id"].astype(int).map(note_map)
    sel["failure_mode_quota_inserted"] = sel["tree_id"].astype(int).map(quota_ins).fillna(False).astype(bool)
    sel["failure_mode_quota_capped"] = sel["tree_id"].astype(int).map(quota_cap).fillna(False).astype(bool)
    sel["dbh5_exception"] = (sel["dbh_5cm_flag"].fillna(False).astype(bool) &
                             sel["selection_note"].str.contains("exception", na=False))
    return sel


def select_60() -> pd.DataFrame:
    pool = build_candidate_pool()
    pool.to_csv(OUT_POOL_CSV, index=False)
    print(f"\n[pool] candidate pool size: {len(pool)}; per ROI:")
    print(pool.groupby("roi_id").size())

    parts = []
    for roi in ROI_ORDER:
        sub = pool[pool["roi_id"] == roi].copy()
        picked = select_for_roi(roi, sub)
        n_break = (picked["failure_mode"] == "breakage").sum()
        print(f"\n[select] {roi} picked {len(picked)} (breakage: {n_break} / strict quota {BREAKAGE_QUOTA[roi]})")
        print(picked["morris_category"].value_counts())
        parts.append(picked)

    out = pd.concat(parts, ignore_index=True)
    keep_cols = [
        "roi_id", "tree_id", "morris_category", "functional_type",
        "failure_mode", "tree_ht", "dbh", "CWS_min",
        "unified_label", "n_loaded_mean",
        "eta_max_mean", "eta_range_mean", "eta_max_gust",
        "A_220", "A_260", "A_300", "A_max", "A_range",
        "point_count", "pointcloud_path",
        "dbh_5cm_flag", "dbh5_exception",
        "failure_mode_quota_inserted", "failure_mode_quota_capped",
        "selection_note",
    ]
    for c in keep_cols:
        if c not in out.columns:
            out[c] = pd.NA
    out = out[keep_cols].copy()
    out["morris_category"] = pd.Categorical(out["morris_category"], categories=CATEGORY_ORDER, ordered=True)
    out["roi_id"] = pd.Categorical(out["roi_id"], categories=ROI_ORDER, ordered=True)
    out = out.sort_values(["roi_id", "morris_category", "tree_id"]).reset_index(drop=True)
    return out


# ---------------------------------------------------------------------------
def build_composition(sample: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for roi in ROI_ORDER:
        sub = sample[sample["roi_id"] == roi]
        for cat in CATEGORY_ORDER:
            n = (sub["morris_category"] == cat).sum()
            rows.append(dict(roi_id=roi, morris_category=cat,
                             target=CATEGORY_TARGETS[cat], selected=int(n),
                             deviation=int(n - CATEGORY_TARGETS[cat])))
        rows.append(dict(roi_id=roi, morris_category="TOTAL",
                         target=20, selected=int(len(sub)),
                         deviation=int(len(sub) - 20)))
    return pd.DataFrame(rows)


def build_fmode_coverage(sample: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for roi in ROI_ORDER:
        sub = sample[sample["roi_id"] == roi]
        n_b = (sub["failure_mode"] == "breakage").sum()
        n_o = (sub["failure_mode"] == "overturning").sum()
        n_ins = sub["failure_mode_quota_inserted"].sum()
        rows.append(dict(roi_id=roi, breakage_quota=BREAKAGE_QUOTA[roi],
                         breakage_selected=int(n_b), overturning_selected=int(n_o),
                         total=int(len(sub)),
                         breakage_share=float(n_b) / max(len(sub), 1),
                         quota_inserted=int(n_ins),
                         quota_met=bool(n_b >= BREAKAGE_QUOTA[roi])))
    rows.append(dict(roi_id="all", breakage_quota=sum(BREAKAGE_QUOTA.values()),
                     breakage_selected=int((sample["failure_mode"] == "breakage").sum()),
                     overturning_selected=int((sample["failure_mode"] == "overturning").sum()),
                     total=int(len(sample)),
                     breakage_share=float((sample["failure_mode"] == "breakage").sum()) / max(len(sample), 1),
                     quota_inserted=int(sample["failure_mode_quota_inserted"].sum()),
                     quota_met=bool((sample["failure_mode"] == "breakage").sum() >= sum(BREAKAGE_QUOTA.values()))))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
def plot_eta_vs_cws(pool: pd.DataFrame, sample: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), sharey=True)
    for ax, roi in zip(axes, ROI_ORDER):
        bg = pool[pool["roi_id"] == roi]
        ax.scatter(bg["CWS_min"], bg["eta_max_mean"],
                   s=8, color="lightgrey", alpha=0.5,
                   label="candidate pool" if roi == ROI_ORDER[0] else None)
        sel = sample[sample["roi_id"] == roi]
        for cat in CATEGORY_ORDER:
            sub = sel[sel["morris_category"] == cat]
            if sub.empty:
                continue
            # marker by failure_mode: o for overturning, ^ for breakage
            for fmode, marker in [("overturning", "o"), ("breakage", "^")]:
                sub_m = sub[sub["failure_mode"] == fmode]
                if sub_m.empty:
                    continue
                ax.scatter(sub_m["CWS_min"], sub_m["eta_max_mean"],
                           s=60, marker=marker,
                           color=CATEGORY_COLORS[cat],
                           edgecolors="black", linewidths=0.5,
                           label=f"{cat}" if (roi == ROI_ORDER[0] and fmode == "overturning") else None)
        ax.axhline(0.7, color="grey", lw=0.6, ls="--")
        ax.axhline(1.0, color="black", lw=0.6, ls="--")
        ax.set_xlabel("CWS_min (m/s)")
        ax.set_title(ROI_LABEL[roi])
        ax.set_xticks([10, 20, 30, 40, 50, 60])
        ax.tick_params(axis="x", labelsize=9)
        ax.grid(alpha=0.3)
        ax.text(0.5, 0.97, f"pool n = {len(bg)}", transform=ax.transAxes,
                ha="center", va="top", fontsize=10,
                bbox=dict(facecolor="white", edgecolor="grey", alpha=0.8, pad=2))
    axes[0].set_ylabel("eta_max_mean")
    handles, labels = axes[0].get_legend_handles_labels()
    # add fmode markers
    from matplotlib.lines import Line2D
    handles += [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="lightgrey",
               markeredgecolor="black", markersize=8, label="overturning"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor="lightgrey",
               markeredgecolor="black", markersize=9, label="breakage"),
    ]
    labels += ["overturning", "breakage"]
    axes[-1].legend(handles, labels, loc="center left",
                    bbox_to_anchor=(1.02, 0.5), fontsize=8, framealpha=0.9)
    fig.suptitle("Morris 60-tree sample — eta_max_mean vs CWS_min (colour = category, marker = failure mode)")
    fig.tight_layout(rect=(0, 0, 0.84, 1))
    fig.savefig(FIG_SCATTER, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_point_count_by_category(sample: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(11, 5))
    cats = CATEGORY_ORDER
    width = 0.25
    x = np.arange(len(cats))
    for i, roi in enumerate(ROI_ORDER):
        sub = sample[sample["roi_id"] == roi]
        means = []
        sx, sy = [], []
        for j, cat in enumerate(cats):
            sc = sub[sub["morris_category"] == cat]
            means.append(sc["point_count"].mean() if len(sc) else 0)
            sx.extend([x[j] + (i - 1) * width] * len(sc))
            sy.extend(sc["point_count"].fillna(0).tolist())
        ax.bar(x + (i - 1) * width, means, width,
               color=["#1f77b4", "#2ca02c", "#d62728"][i], alpha=0.6,
               label=ROI_LABEL[roi])
        ax.scatter(sx, sy, s=18, color="black", alpha=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(cats, rotation=20, ha="right")
    ax.set_ylabel("PLY vertex count")
    ax.set_title("Morris 60-tree sample — point cloud size by category and ROI")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_PCNT, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_failure_mode_by_roi(sample: pd.DataFrame, fmode: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.6))
    x = np.arange(len(ROI_ORDER))
    width = 0.6
    breakage = []
    overturn = []
    for roi in ROI_ORDER:
        sub = sample[sample["roi_id"] == roi]
        breakage.append((sub["failure_mode"] == "breakage").sum())
        overturn.append((sub["failure_mode"] == "overturning").sum())
    ax.bar(x, overturn, width, color=FMODE_COLORS["overturning"], label="overturning")
    ax.bar(x, breakage, width, bottom=overturn,
           color=FMODE_COLORS["breakage"], label="breakage")
    for xi, b, o in zip(x, breakage, overturn):
        ax.text(xi, o + b + 0.3, f"breakage = {b} (quota {BREAKAGE_QUOTA[ROI_ORDER[xi]]})",
                ha="center", fontsize=9)
        ax.text(xi, o / 2, f"{o}", ha="center", va="center", color="white", fontsize=10)
        ax.text(xi, o + b / 2, f"{b}", ha="center", va="center", color="white", fontsize=10)
    ax.set_xticks(x)
    ax.set_xticklabels([ROI_LABEL[r] for r in ROI_ORDER])
    ax.set_ylabel("number of trees")
    ax.set_ylim(0, 25)
    ax.set_title("Morris 60-tree sample — failure-mode coverage by ROI")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_FMODE, dpi=180, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    sample = select_60()
    sample.to_csv(OUT_SAMPLE_CSV, index=False)

    composition = build_composition(sample)
    composition.to_csv(OUT_COMP_CSV, index=False)
    fmode = build_fmode_coverage(sample)
    fmode.to_csv(OUT_FMODE_CSV, index=False)

    pool = pd.read_csv(OUT_POOL_CSV)
    plot_eta_vs_cws(pool, sample)
    plot_point_count_by_category(sample)
    plot_failure_mode_by_roi(sample, fmode)

    print("\n[audit]")
    print(f"  rows: {len(sample)} (expect 60)")
    print(f"  per ROI: {sample.groupby('roi_id', observed=True).size().to_dict()}")
    print(f"  duplicate (roi,tree): {sample.duplicated(['roi_id','tree_id']).sum()}")
    print(f"  null point_count: {sample['point_count'].isna().sum()}")
    print(f"  dbh_5cm_flag: {sample['dbh_5cm_flag'].sum()} (dbh5_exception: {sample['dbh5_exception'].sum()})")
    print(f"  quota_inserted: {sample['failure_mode_quota_inserted'].sum()}")

    print("\n[composition]")
    print(composition.to_string(index=False))
    print("\n[failure-mode coverage]")
    print(fmode.to_string(index=False))

    print("\n[outputs]")
    for p in [OUT_POOL_CSV, OUT_SAMPLE_CSV, OUT_COMP_CSV, OUT_FMODE_CSV,
              FIG_SCATTER, FIG_PCNT, FIG_FMODE]:
        print(f"  {'OK ' if p.exists() else 'MISSING '} {p}")


if __name__ == "__main__":
    main()
