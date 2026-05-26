#!/usr/bin/env python3
"""
AHN DTM GeoTIFF → 地面 mesh
============================
从官方 AHN DTM 0.5m GeoTIFF 裁剪 ROI 区域, 生成地面 STL mesh.

输入:
  - input/M_30DZ2_dtm_05m.tif  (AHN DTM 0.5m COG)
  - roi/small_roi.kml

输出:
  - output/ground/dtm_ground.stl
  - output/ground/dtm_ground.obj
"""

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from pyproj import Transformer
import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

try:
    import rasterio
    from rasterio.mask import mask as rio_mask
    from rasterio.fill import fillnodata
    from rasterio.features import rasterize
    from shapely.geometry import Polygon, mapping
except ImportError as e:
    log.error(f"需要: pip install rasterio shapely\n{e}")
    raise SystemExit(1)


def load_roi_polygon_rd(kml_path: Path) -> Polygon:
    """KML → RD polygon"""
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


def dtm_to_mesh(dtm_array: np.ndarray, transform, nodata: float):
    """
    将 DTM 栅格转为三角网格.
    每个像素中心作为顶点, 4 个相邻像素组成 2 个三角形.
    """
    nrows, ncols = dtm_array.shape
    log.info(f"DTM: {nrows}x{ncols} pixels")

    # 生成顶点坐标
    rows_idx, cols_idx = np.mgrid[0:nrows, 0:ncols]
    # affine transform: x = transform.c + col * transform.a + row * transform.b
    #                   y = transform.f + col * transform.d + row * transform.e
    xs = transform.c + cols_idx * transform.a + rows_idx * transform.b
    ys = transform.f + cols_idx * transform.d + rows_idx * transform.e
    zs = dtm_array.copy()

    # 创建有效性掩码 (排除 nodata 像素)
    valid = ~np.isnan(zs)
    if nodata is not None:
        valid &= (zs != nodata)

    log.info(f"有效像素: {np.sum(valid):,} / {nrows * ncols:,}")

    # 顶点数组
    vertices = np.column_stack([xs.ravel(), ys.ravel(), zs.ravel()])

    # 生成三角面 (每个 2x2 邻域生成 2 个三角形)
    faces = []
    for r in range(nrows - 1):
        for c in range(ncols - 1):
            # 四个角点索引
            i00 = r * ncols + c
            i01 = r * ncols + (c + 1)
            i10 = (r + 1) * ncols + c
            i11 = (r + 1) * ncols + (c + 1)

            # 检查四个点都有效
            if valid[r, c] and valid[r, c + 1] and valid[r + 1, c] and valid[r + 1, c + 1]:
                faces.append([i00, i10, i01])
                faces.append([i01, i10, i11])

    faces = np.array(faces)
    log.info(f"Mesh: {len(vertices):,} vertices, {len(faces):,} faces")
    return vertices, faces


def main():
    base_dir = Path(__file__).parent.parent
    tif_path = base_dir / "input" / "M_30DZ2_dtm_05m.tif"
    kml_path = base_dir / "roi" / "small_roi.kml"
    output_dir = base_dir / "output" / "ground"
    output_dir.mkdir(parents=True, exist_ok=True)

    if not tif_path.exists():
        log.error(f"DTM 文件不存在: {tif_path}")
        return

    # ROI polygon
    roi_poly = load_roi_polygon_rd(kml_path)
    log.info(f"ROI bounds: {roi_poly.bounds}")

    # 读取并裁剪 DTM (裁剪到 bounding box)
    log.info(f"读取 DTM: {tif_path.name}")
    with rasterio.open(tif_path) as src:
        log.info(f"  CRS: {src.crs}, Shape: {src.shape}, Resolution: {src.res}")

        # 裁剪到 ROI bounding box
        out_image, out_transform = rio_mask(
            src, [mapping(roi_poly)], crop=True, nodata=src.nodata
        )
        dtm = out_image[0]  # 单波段
        nodata_val = src.nodata

    nrows, ncols = dtm.shape
    log.info(f"裁剪后: {nrows}x{ncols} pixels, nodata={nodata_val}")

    # ── 步骤 1: 创建 ROI 像素掩码 ──
    # 光栅化 ROI 多边形到裁剪后的栅格
    from rasterio.transform import from_bounds
    roi_mask_arr = rasterize(
        [(mapping(roi_poly), 1)],
        out_shape=(nrows, ncols),
        transform=out_transform,
        fill=0,
        dtype=np.uint8,
    )
    n_inside = np.sum(roi_mask_arr == 1)
    log.info(f"ROI 内像素: {n_inside:,} / {nrows * ncols:,}")

    # ── 步骤 2: 标记有效数据 ──
    valid_data = ~np.isnan(dtm)
    if nodata_val is not None:
        valid_data &= (dtm != nodata_val)

    inside_valid = (roi_mask_arr == 1) & valid_data
    inside_nodata = (roi_mask_arr == 1) & ~valid_data
    log.info(f"ROI 内有效: {np.sum(inside_valid):,}, "
             f"ROI 内 nodata (需填充): {np.sum(inside_nodata):,}")

    # ── 步骤 3: 填充 ROI 内的 nodata 洞 ──
    # 使用 rasterio.fill.fillnodata (距离加权插值)
    # 先把 ROI 外的都设为 nodata, 只保留 ROI 内的有效值作为种子
    fill_arr = dtm.copy().astype(np.float64)
    # 创建 mask: 1=有效数据(用于插值种子), 0=需要填充
    fill_mask = valid_data.astype(np.uint8)

    # 填充 (max_search_distance 控制搜索半径, 设大些确保能填满)
    filled = fillnodata(fill_arr, mask=fill_mask, max_search_distance=500)
    log.info(f"fillnodata 完成")

    # 验证 ROI 内是否还有 nodata
    filled_inside_valid = ~np.isnan(filled) & (roi_mask_arr == 1)
    if nodata_val is not None:
        filled_inside_valid &= (filled != nodata_val)
    remaining_holes = n_inside - np.sum(filled_inside_valid)
    log.info(f"填充后 ROI 内剩余无效像素: {remaining_holes:,}")

    # ── 步骤 4: 只保留 ROI 内的像素, 生成 mesh ──
    # 将 ROI 外的像素设为 NaN
    final_dtm = filled.copy()
    final_dtm[roi_mask_arr == 0] = np.nan

    valid_z = final_dtm[~np.isnan(final_dtm)]
    log.info(f"最终高程范围: [{valid_z.min():.2f}, {valid_z.max():.2f}] m, "
             f"有效像素: {len(valid_z):,}")

    # 转 mesh (使用 NaN 作为 nodata 标记)
    vertices, faces = dtm_to_mesh(final_dtm, out_transform, nodata=None)

    # 保存
    import trimesh
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)

    # 清理无用顶点
    mesh.remove_unreferenced_vertices()
    log.info(f"清理后: {mesh.vertices.shape[0]:,} vertices, {mesh.faces.shape[0]:,} faces")

    stl_path = output_dir / "dtm_ground.stl"
    mesh.export(stl_path, file_type="stl_ascii")
    log.info(f"STL: {stl_path} ({stl_path.stat().st_size/1024/1024:.1f} MB)")

    obj_path = output_dir / "dtm_ground.obj"
    mesh.export(obj_path, file_type="obj")
    log.info(f"OBJ: {obj_path} ({obj_path.stat().st_size/1024/1024:.1f} MB)")

    log.info("完成")


if __name__ == "__main__":
    main()
