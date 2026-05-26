#!/usr/bin/env python3
"""
Phase 1: AHN 属性富化 (Attribute Enrichment)
=============================================
对每棵已分割的树，从原始 AHN LAZ 中提取其树冠范围内的全部点（含完整 LAS 属性），
保存为 enriched numpy 文件，供 Phase 2 SR LAD 计算使用。

匹配策略: bbox 空间查询
  - 对每棵树，按 bbox_min - 0.5m 到 bbox_max + 0.5m 裁剪 AHN 点
  - 树冠点: classification == 1 且 z >= crown_base_z
  - 地面点: classification == 2 (同一 bbox 内的地面回波)

输入:
  - AHN LAZ: input/30DZ2_12_clipped_c1c2_out.laz
  - lad_results.json: output/crowns/lad_results.json
  - tree_parameters_jucker.csv: output/tree_parameters_jucker.csv

输出:
  - output/enriched_trees/tree_{id}.npz  (每棵树)
  - output/enriched_trees/enrichment_summary.csv
"""

import csv
import json
import logging
import sys
from pathlib import Path

import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

try:
    import laspy
except ImportError:
    print("需要 laspy: pip install laspy[lazrs]")
    sys.exit(1)

BUFFER = 0.5  # bbox 缓冲区 (m)


def main():
    base_dir = Path(__file__).parent.parent
    laz_path = base_dir / "input" / "30DZ2_12_clipped_c1c2_out.laz"
    lad_json_path = base_dir / "output" / "crowns" / "lad_results.json"
    csv_path = base_dir / "output" / "tree_parameters_jucker.csv"
    output_dir = base_dir / "output" / "enriched_trees"
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── 1. 加载树参数 ──
    log.info("加载树参数...")
    with open(lad_json_path) as f:
        lad_data = json.load(f)
    trees_lad = {t["tree_id"]: t for t in lad_data["trees"]}

    tree_params = {}
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            tree_params[row["tree_id"]] = row

    log.info(f"  lad_results.json: {len(trees_lad)} 棵树")
    log.info(f"  tree_parameters_jucker.csv: {len(tree_params)} 棵树")

    # ── 2. 加载 AHN LAZ (一次性全部加载) ──
    log.info(f"加载 AHN LAZ: {laz_path}")
    las = laspy.read(str(laz_path))
    n_total = len(las.points)
    log.info(f"  总点数: {n_total:,}")

    # 提取所有需要的字段
    ahn_x = np.array(las.x, dtype=np.float64)
    ahn_y = np.array(las.y, dtype=np.float64)
    ahn_z = np.array(las.z, dtype=np.float64)
    ahn_intensity = np.array(las.intensity, dtype=np.float32)
    ahn_return_number = np.array(las.return_number, dtype=np.uint8)
    ahn_number_of_returns = np.array(las.number_of_returns, dtype=np.uint8)
    ahn_classification = np.array(las.classification, dtype=np.uint8)

    # scan_angle: LAS 1.4 uses scan_angle (scaled), older uses scan_angle_rank
    try:
        ahn_scan_angle = np.array(las.scan_angle, dtype=np.float32)
    except AttributeError:
        try:
            ahn_scan_angle = np.array(las.scan_angle_rank, dtype=np.float32)
        except AttributeError:
            log.warning("无法读取 scan_angle，使用 0 代替")
            ahn_scan_angle = np.zeros(n_total, dtype=np.float32)

    # 释放 las 对象节省内存
    del las

    # 预计算分类掩码
    mask_cls1 = ahn_classification == 1  # 非分类/植被点
    mask_cls2 = ahn_classification == 2  # 地面点

    log.info(f"  classification 1 点数: {mask_cls1.sum():,}")
    log.info(f"  classification 2 点数: {mask_cls2.sum():,}")

    # ── 3. 按 x 排序加速 bbox 过滤 ──
    log.info("按 x 坐标排序以加速 bbox 过滤...")
    sort_idx = np.argsort(ahn_x)
    ahn_x = ahn_x[sort_idx]
    ahn_y = ahn_y[sort_idx]
    ahn_z = ahn_z[sort_idx]
    ahn_intensity = ahn_intensity[sort_idx]
    ahn_return_number = ahn_return_number[sort_idx]
    ahn_number_of_returns = ahn_number_of_returns[sort_idx]
    ahn_scan_angle = ahn_scan_angle[sort_idx]
    mask_cls1 = mask_cls1[sort_idx]
    mask_cls2 = mask_cls2[sort_idx]
    log.info("排序完成")

    # ── 4. 逐棵树富化 ──
    summary_rows = []
    n_trees = len(trees_lad)
    success = 0
    skip = 0

    for i, (tree_id, tl) in enumerate(trees_lad.items()):
        if (i + 1) % 100 == 0:
            log.info(f"  进度: {i+1}/{n_trees}")

        params = tree_params.get(tree_id)
        if params is None:
            skip += 1
            continue

        z_base = float(params["z_base"])
        crown_base_rel = float(params["crown_base_rel_m"])
        crown_base_z = z_base + crown_base_rel

        bbox_min = np.array(tl["bbox_min"])
        bbox_max = np.array(tl["bbox_max"])

        # bbox + buffer 过滤
        x_lo, x_hi = bbox_min[0] - BUFFER, bbox_max[0] + BUFFER
        y_lo, y_hi = bbox_min[1] - BUFFER, bbox_max[1] + BUFFER

        # 利用 x 排序做二分查找
        ix_lo = np.searchsorted(ahn_x, x_lo, side="left")
        ix_hi = np.searchsorted(ahn_x, x_hi, side="right")

        if ix_lo >= ix_hi:
            skip += 1
            continue

        # 在 x 范围内进一步过滤 y
        sl = slice(ix_lo, ix_hi)
        y_mask = (ahn_y[sl] >= y_lo) & (ahn_y[sl] <= y_hi)

        if not np.any(y_mask):
            skip += 1
            continue

        # 提取 bbox 内的索引
        bbox_indices = np.arange(ix_lo, ix_hi)[y_mask]

        # 树冠点: classification == 1, z >= crown_base_z
        crown_mask = mask_cls1[bbox_indices] & (ahn_z[bbox_indices] >= crown_base_z)
        crown_idx = bbox_indices[crown_mask]

        # 地面点: classification == 2
        ground_mask = mask_cls2[bbox_indices]
        ground_idx = bbox_indices[ground_mask]

        n_crown = len(crown_idx)
        n_ground = len(ground_idx)

        if n_crown == 0:
            skip += 1
            continue

        # 保存 .npz
        npz_path = output_dir / f"tree_{tree_id}.npz"
        np.savez(
            npz_path,
            # 树冠点
            x=ahn_x[crown_idx],
            y=ahn_y[crown_idx],
            z=ahn_z[crown_idx],
            intensity=ahn_intensity[crown_idx],
            return_number=ahn_return_number[crown_idx],
            number_of_returns=ahn_number_of_returns[crown_idx],
            scan_angle=ahn_scan_angle[crown_idx],
            # 地面点
            ground_x=ahn_x[ground_idx],
            ground_y=ahn_y[ground_idx],
            ground_z=ahn_z[ground_idx],
            ground_intensity=ahn_intensity[ground_idx],
            ground_return_number=ahn_return_number[ground_idx],
            ground_number_of_returns=ahn_number_of_returns[ground_idx],
            # 元数据
            tree_id=tree_id,
            z_base=z_base,
            crown_base_z=crown_base_z,
            bbox_min=bbox_min,
            bbox_max=bbox_max,
        )

        # 汇总统计
        crown_z = ahn_z[crown_idx]
        crown_int = ahn_intensity[crown_idx]
        crown_rn = ahn_return_number[crown_idx]
        crown_nr = ahn_number_of_returns[crown_idx]

        summary_rows.append({
            "tree_id": tree_id,
            "n_crown_points": n_crown,
            "n_ground_points": n_ground,
            "crown_z_range": f"{crown_z.min():.2f}-{crown_z.max():.2f}",
            "mean_intensity": f"{crown_int.mean():.1f}",
            "pct_first_return": f"{(crown_rn == 1).mean() * 100:.1f}",
            "pct_multi_return": f"{(crown_nr > 1).mean() * 100:.1f}",
        })
        success += 1

    # ── 5. 保存汇总 CSV ──
    summary_csv = output_dir / "enrichment_summary.csv"
    if summary_rows:
        fields = list(summary_rows[0].keys())
        with open(summary_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(summary_rows)

    log.info(f"完成: 成功 {success}, 跳过 {skip}, 总计 {n_trees}")
    log.info(f"输出目录: {output_dir}")
    log.info(f"汇总 CSV: {summary_csv}")

    # 打印统计
    if summary_rows:
        n_crowns = [int(r["n_crown_points"]) for r in summary_rows]
        n_grounds = [int(r["n_ground_points"]) for r in summary_rows]
        log.info(f"树冠点数统计: mean={np.mean(n_crowns):.0f}, "
                 f"median={np.median(n_crowns):.0f}, "
                 f"min={np.min(n_crowns)}, max={np.max(n_crowns)}")
        log.info(f"地面点数统计: mean={np.mean(n_grounds):.0f}, "
                 f"median={np.median(n_grounds):.0f}, "
                 f"min={np.min(n_grounds)}, max={np.max(n_grounds)}")


if __name__ == "__main__":
    main()
