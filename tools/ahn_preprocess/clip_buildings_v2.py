#!/usr/bin/env python3
"""
3D BAG 建筑裁剪 — 只保留完全在 ROI 内的建筑
=============================================
解析 OBJ 中每栋建筑 (按 'o' 行分组), 检查该建筑的
所有顶点是否都在 ROI 多边形内, 只保留完整的建筑.

输入:
  - input/3d bag/*/LoD22-3D.obj
  - roi/small_roi.kml

输出:
  - output/buildings/buildings_lod22_merged.stl
  - output/buildings/buildings_lod22_merged.obj
"""

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import trimesh
from pyproj import Transformer
from shapely.geometry import Polygon, MultiPoint
from shapely.prepared import prep
import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


def load_roi_polygon_rd(kml_path: Path) -> Polygon:
    doc = ET.parse(kml_path)
    coords_el = doc.find(".//{http://www.opengis.net/kml/2.2}coordinates")
    pairs = coords_el.text.strip().split()
    tr = Transformer.from_crs("EPSG:4326", "EPSG:28992", always_xy=True)
    rd = [tr.transform(float(p.split(",")[0]), float(p.split(",")[1])) for p in pairs]
    return Polygon(rd)


def parse_obj_buildings(obj_path: Path):
    """
    解析 OBJ 文件, 按 'o' 行分组, 返回每栋建筑的顶点和面.
    Returns: list of (name, vertices_array, faces_list_of_tuples)
    """
    all_vertices = []   # 全局顶点列表 (1-indexed in OBJ)
    buildings = []       # [(name, face_indices_list)]
    current_name = None
    current_faces = []

    with open(obj_path) as f:
        for line in f:
            line = line.strip()
            if line.startswith("v "):
                parts = line.split()
                all_vertices.append((float(parts[1]), float(parts[2]), float(parts[3])))
            elif line.startswith("o "):
                # 保存前一栋建筑
                if current_name is not None and current_faces:
                    buildings.append((current_name, current_faces))
                current_name = line[2:].strip()
                current_faces = []
            elif line.startswith("f "):
                parts = line.split()[1:]
                # OBJ face indices can be v, v/vt, v/vt/vn
                indices = []
                for p in parts:
                    vi = int(p.split("/")[0])
                    indices.append(vi - 1)  # 转为 0-indexed
                # 三角化 fan
                for i in range(1, len(indices) - 1):
                    current_faces.append((indices[0], indices[i], indices[i + 1]))

    # 最后一栋
    if current_name is not None and current_faces:
        buildings.append((current_name, current_faces))

    all_vertices = np.array(all_vertices)
    return all_vertices, buildings


def filter_buildings_inside_roi(obj_path: Path, roi_poly: Polygon):
    """加载 OBJ, 只保留所有顶点都在 ROI 内的完整建筑"""
    log.info(f"解析 {obj_path.name} ...")
    all_verts, buildings = parse_obj_buildings(obj_path)
    log.info(f"  顶点: {len(all_verts):,}, 建筑: {len(buildings)}")

    prepared_roi = prep(roi_poly)
    kept_meshes = []
    inside_count = 0

    for name, faces_list in buildings:
        faces_arr = np.array(faces_list)
        # 获取此建筑使用的所有顶点索引
        used_idx = np.unique(faces_arr.ravel())
        bldg_verts = all_verts[used_idx]

        # 检查所有 XY 顶点是否在 ROI 内
        bldg_xy = bldg_verts[:, :2]
        mp = MultiPoint(bldg_xy.tolist())
        if not prepared_roi.contains(mp):
            continue

        # 此建筑完全在 ROI 内 → 保留
        inside_count += 1
        # 重新索引顶点
        new_idx_map = np.full(len(all_verts), -1, dtype=int)
        new_idx_map[used_idx] = np.arange(len(used_idx))
        new_faces = new_idx_map[faces_arr]
        mesh = trimesh.Trimesh(
            vertices=all_verts[used_idx], faces=new_faces, process=False
        )
        kept_meshes.append(mesh)

    log.info(f"  完全在 ROI 内: {inside_count}/{len(buildings)} 栋建筑")
    return kept_meshes


def main():
    base_dir = Path(__file__).parent.parent
    kml_path = base_dir / "roi" / "small_roi.kml"
    bag_dir = base_dir / "input" / "3d bag"
    output_dir = base_dir / "output" / "buildings"
    output_dir.mkdir(parents=True, exist_ok=True)

    roi_poly = load_roi_polygon_rd(kml_path)
    log.info(f"ROI bounds: {roi_poly.bounds}")

    obj_files = sorted(bag_dir.glob("*/*LoD22-3D.obj"))
    log.info(f"找到 {len(obj_files)} 个 LoD2.2 tiles")

    all_meshes = []
    for obj_path in obj_files:
        meshes = filter_buildings_inside_roi(obj_path, roi_poly)
        all_meshes.extend(meshes)

    if not all_meshes:
        log.error("没有找到完全在 ROI 内的建筑!")
        return

    merged = trimesh.util.concatenate(all_meshes)
    log.info(f"合并: {merged.vertices.shape[0]:,} verts, {merged.faces.shape[0]:,} faces")

    stl_path = output_dir / "buildings_lod22_merged.stl"
    merged.export(stl_path, file_type="stl_ascii")
    log.info(f"STL: {stl_path} ({stl_path.stat().st_size/1024/1024:.1f} MB)")

    obj_out = output_dir / "buildings_lod22_merged.obj"
    merged.export(obj_out, file_type="obj")
    log.info(f"OBJ: {obj_out} ({obj_out.stat().st_size/1024/1024:.1f} MB)")

    z = merged.vertices[:, 2]
    log.info(f"建筑高度: z=[{z.min():.1f}, {z.max():.1f}] m, "
             f"{len(all_meshes)} 栋完整建筑")


if __name__ == "__main__":
    main()
