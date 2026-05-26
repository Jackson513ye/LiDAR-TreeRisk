#!/usr/bin/env python3
"""Write one Markdown explanation per Step-6 figure."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


ROOT = Path("/Volumes/Elements/thesis_data")
TABLES = ROOT / "risk_analysis/tables"
FIGURES = ROOT / "risk_analysis/figures"

ROI_LABEL = {"roi1": "ROI 1", "roi2": "ROI 2", "roi3": "ROI 3"}
RISK_ORDER = ["Low", "Near-critical", "High"]
SCENARIO_ORDER = ["Stable high", "Direction-sensitive high", "Near-critical", "Low"]
DIRECTIONS = [220, 260, 300]


def roi_label(roi_id: str) -> str:
    return ROI_LABEL.get(roi_id, roi_id)


def fmt(x, digits=3) -> str:
    if pd.isna(x):
        return "NA"
    return f"{x:.{digits}f}"


def pct(x) -> str:
    if pd.isna(x):
        return "NA"
    return f"{100 * x:.1f}%"


def write_md(stem: str, title: str, method: str, content: str, analysis: str) -> Path:
    path = FIGURES / f"{stem}.md"
    body = f"""# {title}

![{title}]({stem}.png)

## 图片是怎么画的
{method}

## 图片内容是什么
{content}

## 简单数据分析
{analysis}
"""
    path.write_text(body, encoding="utf-8")
    print(f"saved: {path}")
    return path


def exposure_notes(exposure: pd.DataFrame) -> list[Path]:
    paths = []
    valid = exposure[exposure["valid_cfd_sample"].eq(True)].copy()
    amax = (
        valid.groupby(["roi_id", "tree_id"], as_index=False)
        .agg(A_max=("A_i_theta", "max"), x=("x", "first"), y=("y", "first"))
    )

    for roi_id, df in amax.groupby("roi_id"):
        stem = f"exposure_Amax_map_{roi_id}"
        med = df["A_max"].median()
        p95 = df["A_max"].quantile(0.95)
        high_share = (df["A_max"] >= 0.8).mean()
        method = (
            "使用 `tree_directional_exposure.csv` 中 `valid_cfd_sample == true` 的树点，"
            "先按 `(roi_id, tree_id)` 取三个方向的 `A_i_theta` 最大值得到 `A_max`。"
            "底图为该 ROI 的 LoD2.2 建筑 footprint，坐标系为 RD New (EPSG:28992)。"
            "树点用统一的连续色标表示 `A_max`，并叠加比例尺、北箭头和统计角注。"
        )
        content = (
            f"图中每个点是一棵树，颜色表示该树在 220/260/300 三个方向中的最大方向暴露因子。"
            f"当前 {roi_label(roi_id)} 有 {len(df):,} 棵有效 CFD 暴露树。"
        )
        analysis = (
            f"{roi_label(roi_id)} 的 median A_max = {fmt(med)}，P95 A_max = {fmt(p95)}。"
            f"`A_max >= 0.8` 的树占 {pct(high_share)}，说明高暴露树只是局部集中，"
            "主要沿街谷开口或迎风通道分布。"
        )
        paths.append(write_md(stem, f"{roi_label(roi_id)} maximum directional exposure map", method, content, analysis))

    for (roi_id, direction), df in valid.groupby(["roi_id", "direction_deg"]):
        stem = f"exposure_A_map_{roi_id}_DD{int(direction)}"
        med = df["A_i_theta"].median()
        p95 = df["A_i_theta"].quantile(0.95)
        method = (
            "使用 `tree_directional_exposure.csv` 中单一风向的 `A_i_theta` 逐树值绘制。"
            "底图为建筑 footprint，树点按方向暴露因子连续着色；三个 ROI 和三个方向共享同一色标范围，"
            "便于直接比较风向造成的暴露差异。"
        )
        content = (
            f"该图展示 {roi_label(roi_id)} 在 DD{int(direction)} 情景下的逐树方向暴露因子。"
            "颜色越亮表示 canopy-top CFD 风速相对于统一参考风速 15.29 m/s 越高。"
        )
        analysis = (
            f"本方向 median A = {fmt(med)}，P95 A = {fmt(p95)}，有效样本数 {len(df):,}。"
            "与同 ROI 的其他方向对比，可用于识别 urban geometry × wind direction 导致的局部加速或遮蔽。"
        )
        paths.append(write_md(stem, f"{roi_label(roi_id)} directional exposure map DD{int(direction)}", method, content, analysis))

    return paths


def distribution_notes(exposure: pd.DataFrame, cws: pd.DataFrame, risk: pd.DataFrame) -> list[Path]:
    paths = []
    valid_exp = exposure[exposure["valid_cfd_sample"].eq(True)].copy()
    med_table = (
        valid_exp.groupby(["roi_id", "direction_deg"])["A_i_theta"]
        .median()
        .unstack()
        .reindex(columns=DIRECTIONS)
    )
    analysis_lines = []
    for roi_id, row in med_table.iterrows():
        best_dir = row.idxmax()
        analysis_lines.append(
            f"{roi_label(roi_id)} median A: DD220={fmt(row.get(220))}, "
            f"DD260={fmt(row.get(260))}, DD300={fmt(row.get(300))}; "
            f"中位暴露最高方向为 DD{int(best_dir)}。"
        )
    paths.append(
        write_md(
            "Aitheta_distribution_by_roi_direction",
            "Cross-ROI directional exposure distribution",
            "使用 `tree_directional_exposure.csv` 中有效 CFD 样本绘制分组 boxplot。x 轴为 ROI，颜色为 DD220/DD260/DD300，y 轴为 `A_i_theta`。",
            "箱线图显示每个 ROI 在三个来风方向下的逐树方向暴露分布，包括中位数、四分位范围、须和离群值。",
            " ".join(analysis_lines)
            + " 这些方向差异支持 Step 5 的 uniform-intensity directional stress test：场景差异来自 CFD 方向暴露，而非不同上游风速。",
        )
    )

    cws_valid = cws[cws["valid_cws"].eq(True)].copy()
    mode_stats = (
        cws_valid.groupby(["roi_id", "failure_mode"])["CWS_min"]
        .agg(["count", "median"])
        .reset_index()
    )
    mode_lines = []
    for roi_id in sorted(cws_valid["roi_id"].unique()):
        sub = mode_stats[mode_stats["roi_id"].eq(roi_id)]
        bits = [
            f"{row.failure_mode}: n={int(row['count'])}, median={fmt(row['median'])} m/s"
            for _, row in sub.iterrows()
        ]
        mode_lines.append(f"{roi_label(roi_id)}: " + "; ".join(bits) + ".")
    paths.append(
        write_md(
            "CWS_distribution_by_roi",
            "Cross-ROI CWS distribution by failure mode",
            "使用 `tree_cws_2H.csv` 中 `valid_cws == true` 的结果绘制箱线图。x 轴为 ROI，颜色区分控制 `CWS_min` 的 failure mode：breakage 或 overturning。",
            "图中比较三个 ROI 的 critical wind speed 分布，展示结构抗力在不同 ROI 与不同 failure mode 下的差异。",
            " ".join(mode_lines)
            + " 三个 ROI 的 dominant failure mode 均为 overturning，说明主导临界风速多由倾覆阈值控制。",
        )
    )

    type_stats = (
        cws_valid.groupby(["roi_id", "functional_type"])["CWS_min"]
        .agg(["count", "median"])
        .reset_index()
    )
    type_lines = []
    for roi_id in sorted(cws_valid["roi_id"].unique()):
        sub = type_stats[type_stats["roi_id"].eq(roi_id)]
        bits = [
            f"{row.functional_type}: n={int(row['count'])}, median={fmt(row['median'])}"
            for _, row in sub.iterrows()
        ]
        type_lines.append(f"{roi_label(roi_id)}: " + "; ".join(bits) + ".")
    paths.append(
        write_md(
            "CWS_distribution_by_roi_byU",
            "CWS distribution by functional type",
            "使用 `tree_cws_2H.csv` 中有效 CWS 结果绘制箱线图。x 轴为 ROI，颜色区分 U1/U2/U3/U4 functional type。",
            "该图用于比较不同功能型树木的结构抗力差异，并辅助解释风险是否主要来自结构属性而非暴露。",
            " ".join(type_lines)
            + " U3/U4 数量较少，解释时应避免过度推广；U1/U2 是主要样本基础。",
        )
    )

    counts = risk.groupby("final_class").size().reindex(RISK_ORDER, fill_value=0)
    total = counts.sum()
    paths.append(
        write_md(
            "risk_class_proportion_stacked",
            "Cross-ROI mean-wind risk class composition",
            "使用 `tree_risk_meanwind_summary.csv` 中 `aggregation_valid == true` 的最终分类绘制堆叠柱图。"
            "分类阈值为 Low: eta_max_mean < 0.70，Near-critical: 0.70-1.00，High: >= 1.00。",
            "每根柱代表一个 ROI，柱内堆叠显示 Low、Near-critical、High 占比。小比例 Near/High 标签被放在柱顶上方，避免与窄色带重叠。",
            f"全部有效树中 Low={int(counts['Low'])} ({pct(counts['Low']/total)})，"
            f"Near-critical={int(counts['Near-critical'])} ({pct(counts['Near-critical']/total)})，"
            f"High={int(counts['High'])} ({pct(counts['High']/total)})。"
            " ROI 2 的 Near+High 占比最高，是后续讨论街谷形态或局部暴露差异的重点。",
        )
    )
    return paths


def risk_map_notes(risk: pd.DataFrame, summary: pd.DataFrame) -> list[Path]:
    paths = []
    for _, row in summary.iterrows():
        roi_id = row["roi_id"]
        risk_roi = risk[risk["roi_id"].eq(roi_id)]
        stem = f"risk_map_meanwind_{roi_id}"
        method = (
            "底图使用 DD260 的 z=DTM+10 m CFD `U_horiz` raw slice，先通过 CFD sample 坐标与 RD New 坐标的仿射关系转回 RD New，"
            "再插值为 contour fill 与等值线。建筑 footprint 叠加为灰色面，树点按 Step 5 的 `final_class` 三色绘制。"
        )
        content = (
            f"该图展示 {roi_label(roi_id)} 的 mean-wind worst-case risk，即每棵树跨三个方向的 `eta_max_mean` 分类。"
            "红色 High 点放大并置于上层，橙色为 Near-critical，绿色为 Low。"
        )
        analysis = (
            f"{roi_label(roi_id)} 有 valid trees={int(row.valid_tree_count)}，"
            f"Low={int(row.count_Low)}，Near={int(row.count_Near)}，High={int(row.count_High)}。"
            f"median eta_max_mean={fmt(row.median_eta_max_mean)}，High proportion={pct(row.prop_High)}，"
            f"Near+High proportion={pct(row.prop_Near_plus_High)}。"
            " 高风险点数量少，应结合局部 CFD 加速区和 CWS 分布共同解释，而不是仅凭点位颜色判断整片区域风险。"
        )
        paths.append(write_md(stem, f"{roi_label(roi_id)} mean-wind risk map", method, content, analysis))
    return paths


def scenario_notes(risk: pd.DataFrame, scenario: pd.DataFrame) -> list[Path]:
    paths = []
    for _, row in scenario.iterrows():
        roi_id = row["roi_id"]
        stem = f"scenario_label_map_{roi_id}"
        method = (
            "使用 `tree_risk_meanwind_summary.csv` 的 `scenario_label` 字段绘制。"
            "底图仅保留建筑 footprint，不叠加 CFD contour，以降低视觉负荷；树点按 Stable high、Direction-sensitive high、Near-critical、Low 四类着色。"
        )
        content = (
            f"该图展示 {roi_label(roi_id)} 中哪些树在多个方向下持续高风险，哪些树只在单一方向或 near-critical 情况下敏感。"
        )
        analysis = (
            f"{roi_label(roi_id)}: Stable high={int(row.Stable_high)}，"
            f"Direction-sensitive high={int(row.Direction_sensitive_high)}，"
            f"Near-critical={int(row.Near_critical)}，Low={int(row.Low)}。"
            " 若 Direction-sensitive high 较多，说明风险更依赖风向与城市几何耦合；若 Stable high 较多，说明结构阈值或局部暴露在多个方向下都不利。"
        )
        paths.append(write_md(stem, f"{roi_label(roi_id)} scenario sensitivity map", method, content, analysis))
    return paths


def main() -> None:
    exposure = pd.read_csv(TABLES / "tree_directional_exposure.csv")
    cws = pd.read_csv(TABLES / "tree_cws_2H.csv")
    risk = pd.read_csv(TABLES / "tree_risk_meanwind_summary.csv")
    risk = risk[risk["aggregation_valid"].eq(True)].copy()
    summary = pd.read_csv(TABLES / "cross_roi_summary.csv")
    scenario = pd.read_csv(TABLES / "cross_roi_scenario_label.csv")

    written = []
    written += exposure_notes(exposure)
    written += distribution_notes(exposure, cws, risk)
    written += risk_map_notes(risk, summary)
    written += scenario_notes(risk, scenario)

    print("=== Figure Markdown descriptions ===")
    print(f"Markdown files written: {len(written)}")


if __name__ == "__main__":
    main()
