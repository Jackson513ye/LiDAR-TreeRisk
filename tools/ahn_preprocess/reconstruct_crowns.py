#!/usr/bin/env python3
"""
树冠重建与 LAD 计算管线
========================
输入:
  - output/individual_trees/*.ply          (703 棵树的分割点云)
  - output/tree_parameters_jucker.csv      (树木参数, 含 crown_base_rel_m)

处理:
  1) 从 PLY 中提取树冠点 (z > z_base + crown_base_rel_m)
  2) CGAL Alpha Wrap 生成水密树冠网格
  3) Beer-Lambert 光线投射计算 LAD
  4) 计算 Darcy-Forchheimer 系数
  5) 输出 STL (snappyHexMesh) + fvOptions (多孔区域)

输出:
  - output/crowns/          crown meshes (PLY + STL)
  - output/crowns/lad_results.json
  - output/openfoam/        fvOptions + snappyHexMeshDict 片段

依赖:
  - numpy, trimesh
  - CGAL Alpha Wrap binary (from thesis_test/CFTree)

文献来源 (LAD 计算方法):
  - Beer-Lambert 透射率法: Monsi & Saeki (1953, 2005 translation)
  - 消光系数 k=0.5: Campbell & Norman (1998), An Introduction to
    Biophysical Ecology, Springer
  - Darcy-Forchheimer 多孔介质法: Koch et al. (2020), Biosystems
    Engineering 190:47-57 — 实验验证的 K vs PAD 关系
  - 阻力系数 Cd=0.2: Endalew et al. (2009), J. Comput. Appl. Math.
    168:17-27; Buccolieri et al. (2018), Sust. Cities & Soc. 41:227-241
"""

import csv
import json
import logging
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Optional

import numpy as np

# [Phase 3] 导入 SR LAD 计算器
try:
    from lad_calculator_sr import calculate_lad_sr
    HAS_SR_CALCULATOR = True
except ImportError:
    HAS_SR_CALCULATOR = False

try:
    import trimesh
except ImportError:
    print("需要 trimesh: pip install trimesh")
    sys.exit(1)

# =====================================================================
# 配置
# =====================================================================
AWRAP_BINARY = Path(
    "/Users/jacksonye/thesis_test/CFTree/src/reconstruction/"
    "AlphaWrap/build/awrap_points"
)
# Alpha Wrap 参数 (相对于 bounding-box 对角线的百分比)
RALPHA = 15.0
ROFFSET = 50.0

# Beer-Lambert
EXTINCTION_K = 0.5        # 消光系数 (随机叶片方向)
# [Phase 3] RAY_SPACING 和 VOXEL_SIZE 仅在 fallback 时使用
RAY_SPACING = 0.3         # 光线网格间距 (m) — fallback only
VOXEL_SIZE = 0.3          # 体素化分辨率 (m) — fallback only

# Darcy-Forchheimer
DRAG_CD = 0.2             # 叶片阻力系数
NU_AIR = 1.5e-5           # 空气运动粘度 (m²/s)

# ── 统一 LAD 模式 (优先级最高，覆盖 SR / 体素 LAD) ──
# 通过环境变量打开: RECONSTRUCT_UNIFORM_LAD=1.0
import os as _os
UNIFORM_LAD: float | None = (
    float(_os.environ["RECONSTRUCT_UNIFORM_LAD"])
    if "RECONSTRUCT_UNIFORM_LAD" in _os.environ
    else None
)

# 最少点数阈值
MIN_CROWN_POINTS = 30

# 日志
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# =====================================================================
# 1. 数据加载
# =====================================================================
def load_tree_params(csv_path: Path) -> dict:
    """加载 tree_parameters_jucker.csv → {tree_id: row_dict}"""
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        return {row["tree_id"]: row for row in reader}


def load_ply_points(ply_path: Path) -> np.ndarray:
    """从 ASCII PLY 文件读取 xyz 坐标"""
    with open(ply_path) as f:
        n_verts = 0
        header_lines = 0
        for line in f:
            header_lines += 1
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
    return np.array(data)


def extract_tree_id_from_filename(fname: str) -> str:
    """tree_1295113_69_Fraxinus_excelsior_Westhofs_Gl.ply → 1295113"""
    parts = fname.split("_")
    return parts[1] if len(parts) >= 2 else fname


# =====================================================================
# 2. 树冠点提取
# =====================================================================
def extract_crown_points(
    points: np.ndarray, z_base: float, crown_base_rel: float
) -> np.ndarray:
    """
    提取树冠点: z > z_base + crown_base_rel_m
    crown_base_rel_m 是树冠底部相对于树底的高度
    """
    crown_z = z_base + crown_base_rel
    mask = points[:, 2] >= crown_z
    return points[mask]


# =====================================================================
# 3. Alpha Wrap
# =====================================================================
def alpha_wrap_crown(
    crown_pts: np.ndarray,
    output_ply: Path,
    ralpha: float = RALPHA,
    roffset: float = ROFFSET,
) -> bool:
    """调用 CGAL Alpha Wrap 二进制程序生成水密网格"""
    if not AWRAP_BINARY.exists():
        log.error(f"Alpha Wrap 二进制不存在: {AWRAP_BINARY}")
        return False

    # 写临时 XYZ 文件 (awrap_points 接受 xyz 格式)
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".xyz", delete=False
    ) as tmp:
        for p in crown_pts:
            tmp.write(f"{p[0]} {p[1]} {p[2]}\n")
        tmp_path = Path(tmp.name)

    try:
        result = subprocess.run(
            [str(AWRAP_BINARY), str(tmp_path), str(ralpha), str(roffset), str(output_ply)],
            check=True,
            capture_output=True,
            text=True,
            timeout=120,
        )
        return output_ply.exists()
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
        log.warning(f"Alpha Wrap 失败: {e}")
        return False
    finally:
        tmp_path.unlink(missing_ok=True)


# =====================================================================
# 4. Beer-Lambert LAD 计算
# =====================================================================
def calculate_transmittance(
    points: np.ndarray,
    ray_spacing: float = RAY_SPACING,
    voxel_size: float = VOXEL_SIZE,
) -> tuple[float, float]:
    """
    垂直光线投射计算透射率

    从 crown 顶部向下发射均匀网格光线, 统计被点云体素遮挡
    的光线比例.

    Returns: (transmittance, path_length_m)
    """
    if len(points) < 5:
        return 1.0, 0.0

    x_min, y_min, z_min = points.min(axis=0)
    x_max, y_max, z_max = points.max(axis=0)

    x_rays = np.arange(x_min, x_max + ray_spacing, ray_spacing)
    y_rays = np.arange(y_min, y_max + ray_spacing, ray_spacing)
    total_rays = len(x_rays) * len(y_rays)
    if total_rays == 0:
        return 1.0, 0.0

    # 体素化点云
    voxel_idx = np.floor(points / voxel_size).astype(np.int64)
    occupied = set(map(tuple, voxel_idx))

    blocked = 0
    z_steps = np.arange(z_min, z_max + voxel_size, voxel_size)
    for x in x_rays:
        vx = int(np.floor(x / voxel_size))
        for y in y_rays:
            vy = int(np.floor(y / voxel_size))
            for z in z_steps:
                vz = int(np.floor(z / voxel_size))
                if (vx, vy, vz) in occupied:
                    blocked += 1
                    break

    transmittance = 1.0 - blocked / total_rays
    path_length = z_max - z_min
    return transmittance, path_length


def calculate_lad(transmittance: float, path_length: float, k: float = EXTINCTION_K) -> float:
    """
    Beer-Lambert: τ = exp(-k · LAD · L)
    => LAD = -ln(τ) / (k · L)
    """
    tau = np.clip(transmittance, 0.01, 0.99)
    if path_length <= 0:
        return 0.0
    return -np.log(tau) / (k * path_length)


def darcy_forchheimer(lad: float, cd: float = DRAG_CD, nu: float = NU_AIR):
    """
    Darcy-Forchheimer 多孔介质系数 (匹配 OpenFOAM explicitPorositySource)

    OpenFOAM DarcyForchheimer 动量源项:
      S = -(μ·d + ρ|U|/2 · f) · U

    标准植被冠层阻力 (Buccolieri et al., 2018; Shaw & Schumann, 1992):
      S_veg = -Cd · a · ρ · |U| · U   (微气象学约定, 无 1/2 因子)

    匹配惯性项:  ρ|U|/2 · f = Cd · a · ρ · |U|
      => f = 2 · Cd · LAD           (惯性阻力, m⁻¹)

    粘性项: 植被阻力以惯性为主导, 无物理粘性阻力类比
      => d ≈ 0                       (粘性阻力, m⁻²)

    来源:
      - Koch et al. (2020) Biosystems Engineering 190:47-57
      - Buccolieri et al. (2018) Urban Forestry & Urban Greening 31:212-220
      - OpenFOAM source: DarcyForchheimer.H — S = -(μd + ρ|U|/2·f)U
    """
    f = 2.0 * cd * lad   # 因子 2 来自 OF Forchheimer 项的 1/2 前缀
    d = 0.0              # 植被无粘性阻力项; 阻力完全由惯性主导
    return d, f


# =====================================================================
# 5. 单棵树处理
# =====================================================================
def process_single_tree(
    ply_path: Path,
    tree_params: dict,
    output_dir: Path,
    enriched_dir: Path = None,  # [Phase 3] 新增参数
) -> Optional[dict]:
    """处理单棵树: 提取树冠 → alpha wrap → LAD → 输出"""
    tree_id = extract_tree_id_from_filename(ply_path.stem)
    params = tree_params.get(tree_id)
    if params is None:
        log.debug(f"未找到参数: {tree_id}")
        return None

    species = params.get("species", "unknown")
    try:
        z_base = float(params["z_base"])
        crown_base_rel = float(params["crown_base_rel_m"])
    except (ValueError, KeyError):
        log.debug(f"{tree_id}: missing/empty z_base or crown_base_rel_m; using 0.0")
        try:
            z_base = float(params.get("z_base") or 0.0)
        except ValueError:
            return None
        crown_base_rel = 0.0

    # 加载点云
    all_pts = load_ply_points(ply_path)
    if len(all_pts) < MIN_CROWN_POINTS:
        log.debug(f"{tree_id}: 点数不足 ({len(all_pts)}), 跳过")
        return None

    # 提取树冠点
    crown_pts = extract_crown_points(all_pts, z_base, crown_base_rel)
    if len(crown_pts) < MIN_CROWN_POINTS:
        # 如果树冠点太少, 使用全部点
        log.debug(f"{tree_id}: 树冠点不足 ({len(crown_pts)}), 使用全部点")
        crown_pts = all_pts

    # Alpha Wrap
    crown_ply = output_dir / f"crown_{tree_id}.ply"
    crown_stl = output_dir / f"crown_{tree_id}.stl"

    ok = alpha_wrap_crown(crown_pts, crown_ply)
    if not ok:
        log.warning(f"{tree_id}: Alpha Wrap 失败")
        return None

    # 加载网格 → 导出 STL
    try:
        mesh = trimesh.load(crown_ply, force="mesh")
        mesh.export(crown_stl, file_type="stl_ascii")
    except Exception as e:
        log.warning(f"{tree_id}: mesh 加载/导出失败: {e}")
        return None

    # 树冠几何信息
    z_crown = crown_pts[:, 2]
    center = crown_pts.mean(axis=0)
    bbox_min = crown_pts.min(axis=0)
    bbox_max = crown_pts.max(axis=0)
    crown_height = float(z_crown.max() - z_crown.min())

    # ── [Phase 3] LAD 计算: 优先使用 SR 方法 ──
    sr_result = None
    # ── 统一 LAD 短路 (最高优先级) ──
    if UNIFORM_LAD is not None:
        lad = UNIFORM_LAD
        path_length = crown_height
        transmittance = float(np.exp(-EXTINCTION_K * lad * max(path_length, 1e-6)))
        lad_method = "uniform"
        pai = lad * crown_height
        pad_profile, pad_heights = [], []
        n_columns = n_columns_with_ground = 0
    elif HAS_SR_CALCULATOR and enriched_dir is not None:
        npz_path = enriched_dir / f"tree_{tree_id}.npz"
        if npz_path.exists():
            try:
                data = np.load(npz_path, allow_pickle=True)
                sr_result = calculate_lad_sr(
                    x=data["x"], y=data["y"], z=data["z"],
                    intensity=data["intensity"],
                    return_number=data["return_number"],
                    number_of_returns=data["number_of_returns"],
                    scan_angle=data["scan_angle"],
                    ground_x=data["ground_x"], ground_y=data["ground_y"],
                    ground_z=data["ground_z"],
                    ground_intensity=data["ground_intensity"],
                    ground_return_number=data["ground_return_number"],
                    ground_number_of_returns=data["ground_number_of_returns"],
                    z_base=z_base,
                    crown_base_z=z_base + crown_base_rel,
                )
            except Exception as e:
                log.warning(f"{tree_id}: SR LAD 计算失败 ({e}), 回退到旧方法")

    if UNIFORM_LAD is not None:
        # already set above; skip SR / fallback branches
        pass
    elif sr_result is not None and sr_result["method"] != "insufficient_data":
        # 使用 SR 结果
        lad = sr_result["LAD_m2_m3"]
        transmittance = sr_result["transmittance_ground"]
        path_length = crown_height
        lad_method = sr_result["method"]
        pai = sr_result["PAI"]
        pad_profile = sr_result["PAD_profile"]
        pad_heights = sr_result["PAD_heights"]
        n_columns = sr_result["n_columns"]
        n_columns_with_ground = sr_result["n_columns_with_ground"]
    else:
        # 旧方法 fallback
        if sr_result is None and enriched_dir is not None:
            log.debug(f"{tree_id}: 无 NPZ 文件, 使用旧体素方法")
        transmittance, path_length = calculate_transmittance(crown_pts)
        lad = calculate_lad(transmittance, path_length)
        lad_method = "voxel_fallback"
        pai = lad * crown_height
        pad_profile = []
        pad_heights = []
        n_columns = 0
        n_columns_with_ground = 0

    d_coeff, f_coeff = darcy_forchheimer(lad)

    result = {
        "tree_id": tree_id,
        "species": species,
        "n_total_points": len(all_pts),
        "n_crown_points": len(crown_pts),
        "crown_ply": str(crown_ply.name),
        "crown_stl": str(crown_stl.name),
        "mesh_vertices": int(mesh.vertices.shape[0]),
        "mesh_faces": int(mesh.faces.shape[0]),
        # 几何
        "center_x": float(center[0]),
        "center_y": float(center[1]),
        "center_z": float(center[2]),
        "bbox_min": bbox_min.tolist(),
        "bbox_max": bbox_max.tolist(),
        "crown_height_m": crown_height,
        # LAD (向后兼容旧字段)
        "transmittance": float(transmittance),
        "path_length_m": float(path_length),
        "LAD_m2_m3": float(lad),
        # Darcy-Forchheimer
        "d_viscous_m2": float(d_coeff),
        "f_inertial_m1": float(f_coeff),
        # [Phase 3] 新增字段
        "PAI": float(pai),
        "PAD_profile": pad_profile,
        "PAD_heights": pad_heights,
        "method": lad_method,
        "n_columns": n_columns,
        "n_columns_with_ground": n_columns_with_ground,
    }

    return result


# =====================================================================
# 6. 主流程
# =====================================================================
def main():
    base_dir = Path(__file__).parent.parent
    tree_dir = base_dir / "output" / "individual_trees"
    csv_path = base_dir / "output" / "tree_parameters_jucker.csv"
    output_dir = base_dir / "output" / "crowns"
    output_dir.mkdir(parents=True, exist_ok=True)

    # [Phase 3] enriched trees 目录
    enriched_dir = base_dir / "output" / "enriched_trees"
    if enriched_dir.exists() and HAS_SR_CALCULATOR:
        log.info(f"检测到富化数据目录: {enriched_dir}")
        log.info("将使用 Arnqvist (2020) SR/AR 列式方法计算 LAD")
    else:
        enriched_dir = None
        log.info("未检测到富化数据或 SR 计算器，使用旧体素方法")

    # 加载参数
    tree_params = load_tree_params(csv_path)
    log.info(f"加载了 {len(tree_params)} 棵树参数")

    # 获取所有 PLY 文件
    ply_files = sorted(
        p for p in tree_dir.glob("tree_*.ply")
        if not p.name.startswith("._")
    )
    log.info(f"找到 {len(ply_files)} 个点云文件")

    # 逐棵处理
    results = []
    failed = 0
    method_counts = {}  # [Phase 3] 跟踪方法使用情况
    for i, ply_path in enumerate(ply_files):
        tree_id = extract_tree_id_from_filename(ply_path.stem)
        log.info(f"[{i+1}/{len(ply_files)}] 处理 {tree_id} ...")

        result = process_single_tree(ply_path, tree_params, output_dir, enriched_dir)
        if result is not None:
            results.append(result)
            m = result.get("method", "voxel_fallback")
            method_counts[m] = method_counts.get(m, 0) + 1
        else:
            failed += 1

        # 每 50 棵打印进度
        if (i + 1) % 50 == 0:
            log.info(
                f"进度: {i+1}/{len(ply_files)}, "
                f"成功: {len(results)}, 失败: {failed}"
            )

    # [Phase 3] 打印方法统计
    log.info(f"LAD 方法分布: {method_counts}")

    # 汇总
    summary = {
        "total_trees": len(ply_files),
        "successful": len(results),
        "failed": failed,
        "method": {
            "crown_geometry": "CGAL Alpha Wrapping (Mael et al., 2022)",
            # [Phase 3] 更新方法描述
            "LAD_method": (
                "Arnqvist et al. (2020) SR/AR column-based Beer-Lambert "
                "(fallback: voxel ray casting)"
            ),
            "LAD_reference": (
                "Arnqvist, Freier & Dellwik (2020) Biogeosciences 17:5939-5952; "
                "Campbell & Norman (1998); "
                "extinction coeff k=0.5 for random leaf orientation"
            ),
            "aerodynamic_reference": (
                "Darcy-Forchheimer porous media: "
                "Koch et al. (2020) Biosystems Eng. 190:47-57; "
                "Drag Cd=0.2: Endalew et al. (2009); "
                "Buccolieri et al. (2018) Sust. Cities & Soc. 41:227-241"
            ),
            "parameters": {
                "alpha_wrap_ralpha": RALPHA,
                "alpha_wrap_roffset": ROFFSET,
                "extinction_k": EXTINCTION_K,
                "drag_cd": DRAG_CD,
                "nu_air_m2s": NU_AIR,
            },
            "methods_breakdown": method_counts,  # [Phase 3]
        },
        "trees": results,
    }

    # 统计
    if results:
        lads = [r["LAD_m2_m3"] for r in results]
        summary["statistics"] = {
            "LAD_mean": float(np.mean(lads)),
            "LAD_median": float(np.median(lads)),
            "LAD_std": float(np.std(lads)),
            "LAD_min": float(np.min(lads)),
            "LAD_max": float(np.max(lads)),
        }

    # 保存
    out_json = output_dir / "lad_results.json"
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    log.info(f"结果保存到 {out_json}")
    if results:
        lads = [r["LAD_m2_m3"] for r in results]
        log.info(
            f"完成: {len(results)}/{len(ply_files)} 棵树, "
            f"LAD 均值={np.mean(lads):.3f} m²/m³"
        )

    # 同时保存 CSV 摘要
    out_csv = output_dir / "crown_summary.csv"
    if results:
        keys = results[0].keys()
        with open(out_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(results)
        log.info(f"CSV 保存到 {out_csv}")


if __name__ == "__main__":
    main()
