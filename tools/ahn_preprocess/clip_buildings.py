#!/usr/bin/env python3
"""
3D BAG 建筑模型裁剪与合并
==========================
将三块 LoD2.2 OBJ tiles 按 ROI 多边形裁剪后合并为单个 STL。

方法:
  1) 加载 OBJ (trimesh)
  2) 用 ROI 多边形 (KML → RD) 判断每个面的中心是否在 ROI 内
  3) 保留 ROI 内的面, 合并三块 tile
  4) 导出 STL

输入:
  - input/3d bag/*/LoD22-3D.obj  (3 tiles)
  - roi/small_roi.kml

输出:
  - output/buildings/buildings_lod22_merged.stl
"""

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import trimesh
from pyproj import Transformer
from shapely.geometry import Polygon, Point
import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


def load_roi_polygon_rd(kml_path: Path) -> Polygon:
    """从 KML 读取 ROI 多边形, 转为 RD (EPSG:28992)"""
    doc = ET.parse(kml_path)
    coords_el = doc.find(".//{http://www.opengis.net/kml/2.2}coordinates")
    pairs = coords_el.text.strip().split()

    tr = Transformer.from_crs("EPSG:4326", "EPSG:28992", always_xy=True)
    rd_coords = []
    for p in pairs:
        lon, lat = float(p.split(",")[0]), float(p.split(",")[1])
        x, y = tr.transform(lon, lat)
        rd_coords.append((x, y))

    return Polygon(rd_coords)


def clip_obj_by_roi(obj_path: Path, roi_poly: Polygon) -> trimesh.Trimesh:
    """
    加载 OBJ, 按 ROI 裁剪.
    保留面中心在 ROI 内的所有面.
    """
    log.info(f"加载 {obj_path.name} ...")
    mesh = trimesh.load(obj_path, force="mesh", process=False)
    log.info(f"  原始: {mesh.vertices.shape[0]} verts, {mesh.faces.shape[0]} faces")

    # 计算每个面的中心 (XY)
    face_centers = mesh.triangles_center
    # 批量判断是否在 ROI 内 — 用 shapely prepared geometry 加速
    from shapely.prepared import prep
    prepared_roi = prep(roi_poly)

    # 分批处理避免内存问题
    mask = np.zeros(len(face_centers), dtype=bool)
    batch_size = 50000
    for start in range(0, len(face_centers), batch_size):
        end = min(start + batch_size, len(face_centers))
        for i in range(start, end):
            mask[i] = prepared_roi.contains(
                Point(face_centers[i, 0], face_centers[i, 1])
            )

    # 提取 ROI 内的面
    roi_faces = mesh.faces[mask]
    if len(roi_faces) == 0:
        log.info(f"  ROI 内无面, 跳过")
        return None

    # 仅保留使用的顶点
    used_verts = np.unique(roi_faces.ravel())
    new_idx = np.full(mesh.vertices.shape[0], -1, dtype=int)
    new_idx[used_verts] = np.arange(len(used_verts))

    clipped = trimesh.Trimesh(
        vertices=mesh.vertices[used_verts],
        faces=new_idx[roi_faces],
        process=False,
    )
    log.info(f"  裁剪后: {clipped.vertices.shape[0]} verts, {clipped.faces.shape[0]} faces")
    return clipped


def main():
    base_dir = Path(__file__).parent.parent
    kml_path = base_dir / "roi" / "small_roi.kml"
    bag_dir = base_dir / "input" / "3d bag"
    output_dir = base_dir / "output" / "buildings"
    output_dir.mkdir(parents=True, exist_ok=True)

    # ROI 多边形
    roi_poly = load_roi_polygon_rd(kml_path)
    log.info(f"ROI bounds: {roi_poly.bounds}")

    # 三块 LoD2.2 tiles
    obj_files = sorted(bag_dir.glob("*/*LoD22-3D.obj"))
    log.info(f"找到 {len(obj_files)} 个 LoD2.2 tiles")

    clipped_meshes = []
    for obj_path in obj_files:
        clipped = clip_obj_by_roi(obj_path, roi_poly)
        if clipped is not None:
            clipped_meshes.append(clipped)

    if not clipped_meshes:
        log.error("没有裁剪到任何建筑!")
        return

    # 合并
    merged = trimesh.util.concatenate(clipped_meshes)
    log.info(f"合并后: {merged.vertices.shape[0]} verts, {merged.faces.shape[0]} faces")

    # 导出 STL
    stl_path = output_dir / "buildings_lod22_merged.stl"
    merged.export(stl_path, file_type="stl_ascii")
    log.info(f"STL 保存: {stl_path} ({stl_path.stat().st_size/1024/1024:.1f} MB)")

    # 也导出 OBJ 方便检查
    obj_path = output_dir / "buildings_lod22_merged.obj"
    merged.export(obj_path, file_type="obj")
    log.info(f"OBJ 保存: {obj_path} ({obj_path.stat().st_size/1024/1024:.1f} MB)")

    # 统计
    z = merged.vertices[:, 2]
    log.info(f"建筑高度范围: z=[{z.min():.1f}, {z.max():.1f}] m")
    log.info(f"完成")


if __name__ == "__main__":
    main()
