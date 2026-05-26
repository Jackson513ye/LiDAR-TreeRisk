#!/usr/bin/env python3
"""Package Stage-1 data-analysis results with writing notes."""

from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd


ROOT = Path("/Volumes/Elements/thesis_data")
TABLES = ROOT / "risk_analysis/tables"
PACKAGE = ROOT / "risk_analysis/thesis_writing_results"
OUT_TABLES = PACKAGE / "tables"

RISK_ORDER = ["Low", "Near-critical", "High"]
SCENARIO_ORDER = ["Stable high", "Direction-sensitive high", "Near-critical", "Low"]
ROI_ORDER = ["roi1", "roi2", "roi3"]


def pct(value: float) -> str:
    if pd.isna(value):
        return "NA"
    return f"{100 * value:.1f}%"


def fmt(value: float, digits: int = 3) -> str:
    if pd.isna(value):
        return "NA"
    return f"{value:.{digits}f}"


def table_md(df: pd.DataFrame, index: bool = False) -> str:
    if index:
        df = df.reset_index()
    df = df.copy()
    for col in df.columns:
        if pd.api.types.is_float_dtype(df[col]):
            df[col] = df[col].map(lambda x: "" if pd.isna(x) else f"{x:.4g}")
    rows = [list(map(str, df.columns))]
    rows.extend(df.astype(str).values.tolist())
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    header = "| " + " | ".join(rows[0][i].ljust(widths[i]) for i in range(len(widths))) + " |"
    sep = "| " + " | ".join("-" * widths[i] for i in range(len(widths))) + " |"
    body = [
        "| " + " | ".join(row[i].ljust(widths[i]) for i in range(len(widths))) + " |"
        for row in rows[1:]
    ]
    return "\n".join([header, sep, *body])


def write_note(stem: str, title: str, content: str, method: str, analysis: str) -> None:
    note = f"""# {title}

## 数据内容
{content}

## 数据产生方式
{method}

## 简单数据分析
{analysis}
"""
    path = OUT_TABLES / f"{stem}.md"
    path.write_text(note, encoding="utf-8")
    print(f"saved note: {path}")


def copy_csv(name: str) -> pd.DataFrame:
    src = TABLES / name
    dst = OUT_TABLES / name
    shutil.copy2(src, dst)
    print(f"copied: {dst}")
    return pd.read_csv(src)


def package_tree_inputs() -> None:
    all_inputs = copy_csv("trees_input_all_rois.csv")
    counts = (
        all_inputs.groupby(["roi_id", "functional_type"])
        .size()
        .unstack(fill_value=0)
        .reindex(index=ROI_ORDER, fill_value=0)
    )
    missing_xy = all_inputs[["x", "y"]].isna().any(axis=1).sum()
    write_note(
        "trees_input_all_rois",
        "TMC input table for all ROIs",
        (
            "`trees_input_all_rois.csv` 是 Step 4 的 ForestGALES TMC 输入合表，"
            "每行是一棵树，包含 `roi_id`, `tree_id`, `functional_type`, `tree_ht`, "
            "`dbh`, `cr_width`, `cr_depth`, `x`, `y`。"
        ),
        (
            "由 `02a_build_trees_input.py` 生成。树高、DBH 和冠幅来自 "
            "`tree_parameters_all_rois.csv`；坐标来自 Step 3 的 "
            "`tree_directional_exposure.csv`；functional type 使用 U1/U2/U3/U4/Unmapped 映射。"
        ),
        (
            f"合表共有 {len(all_inputs):,} 棵树，缺少坐标的树有 {missing_xy} 棵。"
            "功能型分布如下：\n\n"
            + table_md(counts, index=True)
        ),
    )

    for roi_id in ROI_ORDER:
        name = f"trees_input_{roi_id}.csv"
        df = copy_csv(name)
        counts_roi = df["functional_type"].value_counts().to_frame("count")
        write_note(
            f"trees_input_{roi_id}",
            f"TMC input table for {roi_id}",
            f"`{name}` 是 {roi_id} 的 per-ROI TMC 输入表，每行是一棵树。",
            "从 all-ROI 输入表按 `roi_id` 拆分得到，字段定义与 `trees_input_all_rois.csv` 一致。",
            f"{roi_id} 共 {len(df):,} 棵树。功能型分布如下：\n\n{table_md(counts_roi, index=True)}",
        )


def package_directional_exposure() -> pd.DataFrame:
    exposure = copy_csv("tree_directional_exposure.csv")
    valid = exposure[exposure["valid_cfd_sample"].eq(True)].copy()
    invalid = exposure[~exposure["valid_cfd_sample"].eq(True)]
    med = (
        valid.groupby(["roi_id", "direction_deg"])["A_i_theta"]
        .median()
        .unstack()
        .reindex(index=ROI_ORDER)
    )
    amax = (
        valid.groupby(["roi_id", "tree_id"], as_index=False)
        .agg(A_max=("A_i_theta", "max"))
        .groupby("roi_id")["A_max"]
        .agg(["count", "median", lambda x: x.quantile(0.95)])
        .rename(columns={"<lambda_0>": "p95"})
        .reindex(index=ROI_ORDER)
    )
    write_note(
        "tree_directional_exposure",
        "Directional exposure factor table",
        (
            "`tree_directional_exposure.csv` 是 Step 3 主表，每行是一棵树 × 一个风向。"
            "核心字段包括 `U_h_cfd`, `A_i_theta`, `n_sample_points`, 树木几何属性和 RD New 坐标。"
        ),
        (
            "由 `01_compute_directional_exposure.py` 生成。脚本读取 CFD canopy-top wind point samples，"
            "仅保留 `sample_status == ok`，按 `(roi, tree_id, dd)` 对 `U_horiz` 求算术平均，"
            "再用统一参考风速 `U_ref_cfd = 15.29 m/s` 计算 `A_i_theta = U_h_cfd / 15.29`。"
        ),
        (
            f"主表共有 {len(exposure):,} 行，其中 valid CFD 行 {len(valid):,}，invalid 行 {len(invalid):,}。"
            "各 ROI/方向 median A_i_theta 如下：\n\n"
            + table_md(med, index=True)
            + "\n\n每棵树取三方向最大值得到 A_max 后，各 ROI 统计如下：\n\n"
            + table_md(amax, index=True)
        ),
    )
    return exposure


def package_cws() -> pd.DataFrame:
    cws = copy_csv("tree_cws_2H.csv")
    valid = cws[cws["valid_cws"].eq(True)].copy()
    mode_counts = valid["failure_mode"].value_counts().reindex(["overturning", "breakage"], fill_value=0)
    by_roi = (
        valid.groupby(["roi_id", "failure_mode"])
        .size()
        .unstack(fill_value=0)
        .reindex(index=ROI_ORDER, fill_value=0)
    )
    filter_summary = (
        cws.groupby(["roi_id", "filter_reason"])
        .size()
        .unstack(fill_value=0)
        .reindex(index=ROI_ORDER, fill_value=0)
    )
    filter_summary["valid_CWS"] = valid.groupby("roi_id").size().reindex(ROI_ORDER, fill_value=0)
    filter_summary.to_csv(OUT_TABLES / "cws_filter_summary.csv")
    shutil.copy2(TABLES / "cws_filter_summary.md", OUT_TABLES / "source_cws_filter_summary.md")
    print(f"saved: {OUT_TABLES / 'cws_filter_summary.csv'}")
    print(f"copied: {OUT_TABLES / 'source_cws_filter_summary.md'}")

    write_note(
        "tree_cws_2H",
        "ForestGALES 2H CWS table",
        (
            "`tree_cws_2H.csv` 是 Step 4 主表，每行是一棵映射到 U1-U4 的树。"
            "字段包括 2H 邻域统计、`CWS_breakage`, `CWS_overturning`, `CWS_min`, "
            "`failure_mode`, `valid_cws`, `filter_reason`, `dbh_5cm_flag` 等。"
        ),
        (
            "由 `02_run_fg_tmc_2H.R` 调用 `fgr::fg_tmc()` 生成。邻域半径固定为 `2 × tree_ht`，"
            "edge/gap 被中性化为 `dist_edge = 9 × stand_top_ht`, `gap_size = 0`。"
            "过滤规则为 `CWS_min` 为 NA、≤0 或 >60 m/s 时标为 invalid。"
        ),
        (
            f"有效 CWS 树共 {len(valid):,} 棵；控制失效模式中 overturning={int(mode_counts['overturning'])} "
            f"({pct(mode_counts['overturning']/len(valid))})，breakage={int(mode_counts['breakage'])} "
            f"({pct(mode_counts['breakage']/len(valid))})。按 ROI 的 failure mode 分布如下：\n\n"
            + table_md(by_roi, index=True)
        ),
    )
    write_note(
        "cws_filter_summary",
        "CWS filter summary",
        (
            "`cws_filter_summary.csv` 汇总 Step 4 过滤前后的样本量，按 ROI 统计 `NA`, `negative`, `>60`, "
            "以及 valid CWS 数量。`source_cws_filter_summary.md` 是原始 markdown 版本。"
        ),
        "由 `tree_cws_2H.csv` 的 `filter_reason` 和 `valid_cws` 字段重新汇总生成。",
        "过滤摘要如下：\n\n" + table_md(filter_summary, index=True),
    )
    return cws


def package_meanwind() -> tuple[pd.DataFrame, pd.DataFrame]:
    long = copy_csv("tree_risk_meanwind_long.csv")
    summary = copy_csv("tree_risk_meanwind_summary.csv")

    long_counts = long["risk_class"].value_counts().reindex(RISK_ORDER, fill_value=0).to_frame("count")
    long_roi = (
        long.groupby(["roi_id", "risk_class"])
        .size()
        .unstack(fill_value=0)
        .reindex(index=ROI_ORDER, columns=RISK_ORDER, fill_value=0)
    )
    final_counts = summary["final_class"].value_counts().reindex(RISK_ORDER, fill_value=0).to_frame("count")
    final_roi = (
        summary.groupby(["roi_id", "final_class"])
        .size()
        .unstack(fill_value=0)
        .reindex(index=ROI_ORDER, columns=RISK_ORDER, fill_value=0)
    )
    mode_by_class = summary.merge(
        pd.read_csv(TABLES / "tree_cws_2H.csv")[["roi_id", "tree_id", "failure_mode"]],
        on=["roi_id", "tree_id"],
        how="left",
    )
    mode_class = (
        mode_by_class.groupby(["final_class", "failure_mode"])
        .size()
        .unstack(fill_value=0)
        .reindex(index=RISK_ORDER, fill_value=0)
    )
    eta_quant = summary["eta_max_mean"].quantile([0, 0.5, 0.95, 0.99, 1]).to_frame("eta_max_mean")

    write_note(
        "tree_risk_meanwind_long",
        "Mean-wind risk long table",
        (
            "`tree_risk_meanwind_long.csv` 是 Step 5 的树 × scenario 长表。每行是一棵树在 S1/S3/S4 "
            "之一的 mean-wind 风险指标，包含 `A_i_theta`, `U_h_mean`, `CWS_min`, `eta`, `SM`, `risk_class`。"
        ),
        (
            "由 `03_compute_meanwind_risk.py` 生成。脚本将 Step 3 暴露表与 Step 4 有效 CWS 表按树 join，"
            "使用 uniform-intensity 设计令 `U_h_mean = U_h_cfd`，计算 `eta = U_h_mean / CWS_min` "
            "和 `SM = CWS_min - U_h_mean`。当前阈值为 Low < 0.70, Near-critical 0.70-1.00, High ≥ 1.00。"
        ),
        (
            f"长表共有 {len(long):,} 行。总体 risk_class 数量：\n\n{table_md(long_counts, index=True)}"
            "\n\n按 ROI 汇总如下：\n\n" + table_md(long_roi, index=True)
        ),
    )
    write_note(
        "tree_risk_meanwind_summary",
        "Mean-wind per-tree summary table",
        (
            "`tree_risk_meanwind_summary.csv` 是 Step 5 的 per-tree 聚合表。每行是一棵有效 CWS 树，"
            "包含三个场景的 `eta`/`SM`、`eta_max_mean`, `SM_min_mean`, `final_class`, `scenario_label` 等。"
        ),
        (
            "由 `tree_risk_meanwind_long.csv` 按 `(roi_id, tree_id)` 聚合得到。"
            "`eta_max_mean` 是三方向中的最大 η，`SM_min_mean` 是三方向中的最小 safety margin。"
            "最终分类使用 0.70/1.00 阈值。"
        ),
        (
            f"summary 表共有 {len(summary):,} 棵树，全部 `aggregation_valid == true`。总体 final_class：\n\n"
            + table_md(final_counts, index=True)
            + "\n\n按 ROI 汇总：\n\n"
            + table_md(final_roi, index=True)
            + "\n\nfinal_class 与控制失效模式交叉表：\n\n"
            + table_md(mode_class, index=True)
            + "\n\neta_max_mean 分位数：\n\n"
            + table_md(eta_quant, index=True)
        ),
    )
    return long, summary


def package_cross_roi() -> None:
    cross = copy_csv("cross_roi_summary.csv")
    scenario = copy_csv("cross_roi_scenario_label.csv")
    compact = cross[
        [
            "roi_id",
            "valid_tree_count",
            "median_eta_max_mean",
            "median_CWS_min",
            "median_A_max",
            "count_Low",
            "count_Near",
            "count_High",
            "prop_High",
            "prop_Near_plus_High",
            "high_density_per_km2",
        ]
    ]
    write_note(
        "cross_roi_summary",
        "Cross-ROI summary table",
        (
            "`cross_roi_summary.csv` 是 Step 6 的跨 ROI 汇总表，每行一个 ROI。"
            "字段覆盖有效树数、CWS 中位数/IQR、dominant failure mode、三方向 median A、"
            "median A_max、median eta、风险类别数量与比例、建筑 convex hull 面积和 High 密度。"
        ),
        (
            "由 `04d_scenario_label_map_and_summary.py` 基于 Step 3/4/5 输出生成。"
            "面积使用建筑 footprint union 的 convex hull 面积，High 密度为 `count_High / area_km2`。"
        ),
        (
            "核心跨 ROI 指标如下：\n\n"
            + table_md(compact, index=False)
            + "\n\nROI 2 的 High 和 Near+High 比例最高，说明在当前 controlled directional stress test 下，"
            "低层均匀 ROI 2 的局部暴露/结构组合产生了更高的风险占比；ROI 3 的 Near+High 比例次之，ROI 1 最低。"
        ),
    )
    write_note(
        "cross_roi_scenario_label",
        "Cross-ROI scenario-label frequency table",
        (
            "`cross_roi_scenario_label.csv` 按 ROI 汇总 `scenario_label` 四类数量："
            "Stable_high, Direction_sensitive_high, Near_critical, Low。"
        ),
        "由 `tree_risk_meanwind_summary.csv` 的 `scenario_label` 字段分组计数生成。",
        (
            "频次表如下：\n\n"
            + table_md(scenario, index=False)
            + "\n\nROI 2 同时具有最多的 Stable high、Direction-sensitive high 和 Near-critical 树，"
            "说明其高风险/近临界点不仅数量更多，也包含一定的风向敏感性。"
        ),
    )


def write_readme() -> None:
    readme = """# Thesis Writing Results Package

This folder collects the tabular Stage-1 risk-analysis outputs used for thesis writing.

## Structure

- `tables/`: copied CSV result tables plus one `.md` explanation for each result.
- `tables/source_cws_filter_summary.md`: original markdown filter summary copied from `risk_analysis/tables/`.

## Main Interpretation Notes

- Mean-wind risk uses the controlled directional stress-test design: `U_ref = 15.29 m/s` for all three directions.
- Current risk thresholds are `Low < 0.70`, `Near-critical = 0.70-1.00`, and `High >= 1.00`.
- `failure_mode` is the ForestGALES controlling mechanical mode, not observed damage.
- Figures already have separate `.md` descriptions in `risk_analysis/figures/`.
"""
    path = PACKAGE / "README.md"
    path.write_text(readme, encoding="utf-8")
    print(f"saved: {path}")


def main() -> None:
    PACKAGE.mkdir(parents=True, exist_ok=True)
    OUT_TABLES.mkdir(parents=True, exist_ok=True)
    package_tree_inputs()
    package_directional_exposure()
    package_cws()
    package_meanwind()
    package_cross_roi()
    write_readme()
    print("=== thesis writing result package complete ===")
    print(f"Package directory: {PACKAGE}")


if __name__ == "__main__":
    main()
