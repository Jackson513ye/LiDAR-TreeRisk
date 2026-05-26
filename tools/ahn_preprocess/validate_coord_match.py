#!/usr/bin/env python3
"""
Phase 0: PLY ↔ AHN LAZ 坐标匹配验证
====================================
验证 PLY 点云坐标能否精确匹配回原始 AHN LAZ 文件，
确定空间连接的可行性和匹配策略。

输入:
  - AHN LAZ: input/30DZ2_12_clipped_c1c2_out.laz
  - PLY:     output/individual_trees/tree_*.ply

输出: stdout 汇总报告
"""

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

from scipy.spatial import KDTree


def load_ply_points(ply_path: Path, max_points: int = 500) -> np.ndarray:
    """从 ASCII PLY 文件读取 xyz 坐标，最多取 max_points 个点"""
    with open(ply_path) as f:
        n_verts = 0
        for line in f:
            if line.startswith("element vertex"):
                n_verts = int(line.strip().split()[-1])
            if line.strip() == "end_header":
                break
        data = []
        for i, line in enumerate(f):
            if i >= n_verts:
                break
            parts = line.strip().split()
            data.append([float(parts[0]), float(parts[1]), float(parts[2])])

    pts = np.array(data)
    if len(pts) > max_points:
        rng = np.random.RandomState(42)
        idx = rng.choice(len(pts), max_points, replace=False)
        pts = pts[idx]
    return pts


def main():
    base_dir = Path(__file__).parent.parent
    laz_path = base_dir / "input" / "30DZ2_12_clipped_c1c2_out.laz"
    tree_dir = base_dir / "output" / "individual_trees"

    if not laz_path.exists():
        log.error(f"LAZ 文件不存在: {laz_path}")
        sys.exit(1)

    # ── 1. 加载 AHN LAZ ──
    log.info(f"加载 AHN LAZ: {laz_path}")
    las = laspy.read(str(laz_path))
    log.info(f"  总点数: {len(las.points):,}")
    log.info(f"  Point Format: {las.point_format.id}")

    # 过滤 classification in {1, 2}
    cls = las.classification
    mask = (cls == 1) | (cls == 2)
    log.info(f"  classification 1+2 点数: {mask.sum():,} ({mask.sum()/len(cls)*100:.1f}%)")

    ahn_xyz = np.column_stack([
        np.array(las.x[mask]),
        np.array(las.y[mask]),
        np.array(las.z[mask]),
    ])
    log.info(f"  过滤后用于匹配的点数: {len(ahn_xyz):,}")

    # ── 2. 构建 KD-Tree ──
    log.info("构建 KD-Tree（可能需要 1-2 分钟）...")
    tree = KDTree(ahn_xyz)
    log.info("KD-Tree 构建完成")

    # ── 3. 随机采样 10 棵树 ──
    ply_files = sorted(tree_dir.glob("tree_*.ply"))
    log.info(f"找到 {len(ply_files)} 个 PLY 文件")

    rng = np.random.RandomState(42)
    n_sample = min(10, len(ply_files))
    sample_idx = rng.choice(len(ply_files), n_sample, replace=False)
    sample_files = [ply_files[i] for i in sample_idx]

    # ── 4. 逐棵匹配 ──
    all_dists = []
    per_tree_stats = []

    for ply_path in sample_files:
        pts = load_ply_points(ply_path, max_points=500)
        if len(pts) == 0:
            continue

        dists, _ = tree.query(pts)
        all_dists.append(dists)

        stats = {
            "file": ply_path.name,
            "n_pts": len(pts),
            "p50": np.percentile(dists, 50),
            "p90": np.percentile(dists, 90),
            "p99": np.percentile(dists, 99),
            "max": np.max(dists),
            "exact_001": np.mean(dists < 0.001) * 100,
            "near_01": np.mean(dists < 0.01) * 100,
            "near_05": np.mean(dists < 0.05) * 100,
            "near_10": np.mean(dists < 0.1) * 100,
        }
        per_tree_stats.append(stats)

    # ── 5. 打印汇总 ──
    print("\n" + "=" * 90)
    print("PLY ↔ AHN LAZ 坐标匹配验证报告")
    print("=" * 90)

    header = f"{'文件':<55} {'点数':>5} {'p50':>8} {'p90':>8} {'p99':>8} {'max':>8}"
    print(f"\n{header}")
    print("-" * 90)
    for s in per_tree_stats:
        print(
            f"{s['file']:<55} {s['n_pts']:>5} "
            f"{s['p50']:>8.4f} {s['p90']:>8.4f} {s['p99']:>8.4f} {s['max']:>8.4f}"
        )

    print(f"\n{'匹配率 (%)':<55} {'<0.001m':>8} {'<0.01m':>8} {'<0.05m':>8} {'<0.1m':>8}")
    print("-" * 90)
    for s in per_tree_stats:
        print(
            f"{s['file']:<55} "
            f"{s['exact_001']:>8.1f} {s['near_01']:>8.1f} "
            f"{s['near_05']:>8.1f} {s['near_10']:>8.1f}"
        )

    # 总体统计
    all_d = np.concatenate(all_dists)
    print(f"\n{'总体统计':=^90}")
    print(f"  采样树数: {len(per_tree_stats)}")
    print(f"  总采样点数: {len(all_d)}")
    print(f"  距离分布:  p50={np.percentile(all_d, 50):.4f}m, "
          f"p90={np.percentile(all_d, 90):.4f}m, "
          f"p99={np.percentile(all_d, 99):.4f}m, "
          f"max={np.max(all_d):.4f}m")
    print(f"  精确匹配率 (<0.001m): {np.mean(all_d < 0.001) * 100:.1f}%")
    print(f"  近似匹配率 (<0.01m):  {np.mean(all_d < 0.01) * 100:.1f}%")
    print(f"  近似匹配率 (<0.05m):  {np.mean(all_d < 0.05) * 100:.1f}%")
    print(f"  近似匹配率 (<0.1m):   {np.mean(all_d < 0.1) * 100:.1f}%")

    exact_rate = np.mean(all_d < 0.001) * 100
    near_rate = np.mean(all_d < 0.01) * 100

    print(f"\n{'诊断':=^90}")
    if exact_rate > 95:
        print("  ✅ 精确匹配率 > 95%: SaT 保留了原始坐标，可使用精确匹配策略 (策略 A)")
    elif near_rate > 95:
        print("  ⚠️  精确匹配率低但近似匹配率 > 95%: 可能有浮点截断")
        print("      建议使用 bbox 空间查询策略 (策略 B)")
        # 分析偏移模式
        median_offset = np.median(all_d)
        print(f"      中位偏移距离: {median_offset:.4f}m")
    else:
        print("  ❌ 匹配率极低: 可能存在 CRS 差异或坐标变换问题")
        print("      需要检查 PLY 和 LAZ 的坐标系是否一致")
        # 分析 XYZ 各轴偏移
        sample_pts = load_ply_points(sample_files[0], max_points=100)
        nn_dists, nn_idx = tree.query(sample_pts)
        nn_pts = ahn_xyz[nn_idx]
        offsets = sample_pts - nn_pts
        print(f"      X 偏移: mean={offsets[:,0].mean():.2f}, std={offsets[:,0].std():.2f}")
        print(f"      Y 偏移: mean={offsets[:,1].mean():.2f}, std={offsets[:,1].std():.2f}")
        print(f"      Z 偏移: mean={offsets[:,2].mean():.2f}, std={offsets[:,2].std():.2f}")

    print("=" * 90)


if __name__ == "__main__":
    main()
