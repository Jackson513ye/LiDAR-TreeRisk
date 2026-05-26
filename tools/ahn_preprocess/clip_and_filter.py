"""
Clip AHN LAZ point cloud by KML study area polygon and filter to class 1 & 2.

Steps:
  1. Parse the KML polygon (WGS84 / EPSG:4326)
  2. Transform polygon to RD New (EPSG:28992) using the official RDNAPTRANS2018
     pipeline via pyproj (Amersfoort to WGS 84 (4))
  3. Read LAZ, clip points inside the polygon
  4. Keep only classification 1 (unclassified) and 2 (ground)
  5. Write result to LAZ
"""

import xml.etree.ElementTree as ET
from pathlib import Path

import laspy
import numpy as np
import pyproj
from shapely.geometry import Point, Polygon
from shapely.prepared import prep

# ── paths ────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
LAZ_IN = ROOT / "input" / "30DZ2_12.LAZ"
KML_IN = ROOT / "roi" / "small_roi.kml"
OUT_DIR = ROOT / "ahn_preprocess" / "output"
LAZ_OUT = OUT_DIR / "30DZ2_12_clipped_c1c2.laz"


# ── 1. parse KML ────────────────────────────────────────────────────────────
def parse_kml_polygon(kml_path: Path) -> list[tuple[float, float]]:
    """Return list of (lon, lat) from the first <coordinates> in a KML."""
    ns = {"kml": "http://www.opengis.net/kml/2.2"}
    tree = ET.parse(kml_path)
    coords_text = tree.find(".//kml:coordinates", ns).text.strip()
    coords = []
    for triplet in coords_text.split():
        lon, lat, *_ = triplet.split(",")
        coords.append((float(lon), float(lat)))
    return coords


# ── 2. transform WGS84 → RD New (official RDNAPTRANS2018) ───────────────────
def wgs84_to_rdnew(coords_lonlat: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """
    Transform (lon, lat) list to (x, y) in EPSG:28992.

    pyproj automatically selects the best available operation, which is
    'Inverse of Amersfoort to WGS 84 (4)' — the official RDNAPTRANS2018
    transformation maintained by NSGI (Netherlands).
    """
    transformer = pyproj.Transformer.from_crs(
        "EPSG:4326", "EPSG:28992", always_xy=True
    )
    xs, ys = transformer.transform(
        [c[0] for c in coords_lonlat],
        [c[1] for c in coords_lonlat],
    )
    return list(zip(xs, ys))


# ── 3-5. clip & filter ──────────────────────────────────────────────────────
def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # ── polygon ──────────────────────────────────────────────────────────
    lonlat = parse_kml_polygon(KML_IN)
    print(f"KML polygon: {len(lonlat)} vertices (WGS84)")

    rdnew = wgs84_to_rdnew(lonlat)
    polygon = Polygon(rdnew)
    prep_poly = prep(polygon)  # fast spatial index
    print(f"Polygon bounds (RD New): {polygon.bounds}")

    # ── read LAZ ─────────────────────────────────────────────────────────
    print(f"Reading {LAZ_IN.name} …")
    las = laspy.read(LAZ_IN)
    n_total = len(las.points)
    print(f"  total points: {n_total:,}")

    # ── filter by classification first (fast, reduces work for clip) ──────
    class_mask = np.isin(las.classification, [1, 2])
    n_class = class_mask.sum()
    print(f"  class 1+2 points: {n_class:,}  ({n_class / n_total * 100:.1f}%)")

    # ── bounding-box pre-filter ──────────────────────────────────────────
    minx, miny, maxx, maxy = polygon.bounds
    bbox_mask = (
        class_mask
        & (las.x >= minx) & (las.x <= maxx)
        & (las.y >= miny) & (las.y <= maxy)
    )
    n_bbox = bbox_mask.sum()
    print(f"  after bbox filter: {n_bbox:,}")

    # ── point-in-polygon ─────────────────────────────────────────────────
    idx = np.where(bbox_mask)[0]
    xs = las.x[idx]
    ys = las.y[idx]

    inside = np.array(
        [prep_poly.contains(Point(x, y)) for x, y in zip(xs, ys)],
        dtype=bool,
    )
    final_idx = idx[inside]
    print(f"  inside polygon: {len(final_idx):,}")

    # ── write output ─────────────────────────────────────────────────────
    out_las = laspy.LasData(las.header)
    out_las.points = las.points[final_idx]
    out_las.write(LAZ_OUT)
    print(f"Saved → {LAZ_OUT}  ({LAZ_OUT.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
