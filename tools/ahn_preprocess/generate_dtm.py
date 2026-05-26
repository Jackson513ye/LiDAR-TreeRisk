#!/usr/bin/env python3
"""
DTM 地面 mesh 生成
==================
从 AHN5 LAZ 中提取 class 2 (地面) 点,
按 ROI 裁剪, Delaunay 三角化生成地面 STL mesh.

输入:
  - input/30DZ2_12_clipped_c1c2_out.laz  (class 1+2)
  - roi/small_roi.kml

输出:
  - output/ground/dtm_ground.stl
"""

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import laspy
from pyproj import Transformer
from scipy.spatial import Delaunay
import trimesh
import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


def load_roi_polygon_rd(kml_path: Path):
    """从 KML 读取 ROI 多边形顶点 (RD)"""
    doc = ET.parse(kml_path)
    coords_el = doc.find(".//{http://www.opengis.net/kml/2.2}coordinates")
    pairs = coords_el.text.strip().split()

    tr = Transformer.from_crs("EPSG:4326", "EPSG:28992", always_xy=True)
    rd_coords = []
    for p in pairs:
        lon, lat = float(p.split(",")[0]), float(p.split(",")[1])
        x, y = tr.transform(lon, lat)
        rd_coords.append((x, y))
    return np.array(rd_coords)


def points_in_polygon(pts_xy, polygon):
    """射线法判断点是否在多边形内 (矢量化)"""
    from shapely.geometry import Polygon as ShapelyPolygon, MultiPoint
    from shapely import vectorized

    poly = ShapelyPolygon(polygon)
    # 用 shapely vectorized (如可用) 或者逐批处理
    try:
        mask = vectorized.contains(poly, pts_xy[:, 0], pts_xy[:, 1])
    except (AttributeError, ImportError):
        # fallback: 用 prepared geometry
        from shapely.prepared import prep
        from shapely.geometry import Point
        ppoly = prep(poly)
        mask = np.array([ppoly.contains(Point(x, y)) for x, y in pts_xy])
    return mask


def main():
    base_dir = Path(__file__).parent.parent
    laz_path = base_dir / "input" / "30DZ2_12_clipped_c1c2_out.laz"
    kml_path = base_dir / "roi" / "small_roi.kml"
    output_dir = base_dir / "output" / "ground"
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1) 读取 ROI
    roi_verts = load_roi_polygon_rd(kml_path)
    log.info(f"ROI: {len(roi_verts)} vertices")

    # 2) 读取 LAZ, 仅 class 2
    log.info(f"读取 LAZ: {laz_path.name}")
    las = laspy.read(laz_path)
    ground_mask = las.classification == 2
    x = np.array(las.x[ground_mask])
    y = np.array(las.y[ground_mask])
    z = np.array(las.z[ground_mask])
    log.info(f"Class 2 地面点: {len(x):,}")

    # 3) 按 ROI 裁剪
    pts_xy = np.column_stack([x, y])
    in_roi = points_in_polygon(pts_xy, roi_verts)
    x, y, z = x[in_roi], y[in_roi], z[in_roi]
    log.info(f"ROI 内地面点: {len(x):,}")

    if len(x) < 10:
        log.error("地面点太少!")
        return

    # 4) 降采样 (可选 — 如果点太多)
    # 对于 ~560x506m 区域, 0.5m 网格大约 1120x1012 ≈ 113万点
    # 194万点密度足够, 但 Delaunay 在百万级别也能跑
    # 这里用 0.5m 网格降采样以加速
    grid_size = 0.5  # m
    log.info(f"网格降采样: {grid_size}m ...")

    xi = np.floor(x / grid_size).astype(np.int64)
    yi = np.floor(y / grid_size).astype(np.int64)
    # 每个网格格取均值
    keys = xi * 1000000 + yi  # 唯一键
    unique_keys, inverse = np.unique(keys, return_inverse=True)

    x_ds = np.zeros(len(unique_keys))
    y_ds = np.zeros(len(unique_keys))
    z_ds = np.zeros(len(unique_keys))
    counts = np.zeros(len(unique_keys))

    np.add.at(x_ds, inverse, x)
    np.add.at(y_ds, inverse, y)
    np.add.at(z_ds, inverse, z)
    np.add.at(counts, inverse, 1)

    x_ds /= counts
    y_ds /= counts
    z_ds /= counts

    log.info(f"降采样后: {len(x_ds):,} 点")

    # 5) Delaunay 三角化 (2D)
    log.info("Delaunay 三角化 ...")
    points_2d = np.column_stack([x_ds, y_ds])
    tri = Delaunay(points_2d)
    log.info(f"三角面数: {len(tri.simplices):,}")

    # 移除过长的三角形 (边界处的长条三角形)
    vertices_3d = np.column_stack([x_ds, y_ds, z_ds])
    max_edge_len = 3.0  # m, 超过则移除
    v0 = vertices_3d[tri.simplices[:, 0]]
    v1 = vertices_3d[tri.simplices[:, 1]]
    v2 = vertices_3d[tri.simplices[:, 2]]
    e01 = np.linalg.norm(v1 - v0, axis=1)
    e12 = np.linalg.norm(v2 - v1, axis=1)
    e20 = np.linalg.norm(v0 - v2, axis=1)
    max_edge = np.maximum(e01, np.maximum(e12, e20))
    valid = max_edge < max_edge_len
    clean_faces = tri.simplices[valid]
    log.info(f"清理后三角面: {len(clean_faces):,} (移除 {np.sum(~valid):,} 长边三角形)")

    # 6) 构建 mesh
    mesh = trimesh.Trimesh(vertices=vertices_3d, faces=clean_faces, process=False)

    # 导出 STL
    stl_path = output_dir / "dtm_ground.stl"
    mesh.export(stl_path, file_type="stl_ascii")
    log.info(f"STL: {stl_path} ({stl_path.stat().st_size/1024/1024:.1f} MB)")

    # 导出 OBJ
    obj_path = output_dir / "dtm_ground.obj"
    mesh.export(obj_path, file_type="obj")
    log.info(f"OBJ: {obj_path} ({obj_path.stat().st_size/1024/1024:.1f} MB)")

    log.info(f"地面高度: z=[{z_ds.min():.2f}, {z_ds.max():.2f}] m")
    log.info("完成")


if __name__ == "__main__":
    main()
