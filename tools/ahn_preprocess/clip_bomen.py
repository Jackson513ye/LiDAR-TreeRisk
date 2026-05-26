"""Clip bomen_denhaag.gpkg by KML study area and save to input/."""

import xml.etree.ElementTree as ET
from pathlib import Path

import geopandas as gpd
import pyproj
from shapely.geometry import Polygon

ROOT = Path(__file__).resolve().parent.parent

# ── Parse KML polygon (WGS84) ───────────────────────────────────────────
ns = {"kml": "http://www.opengis.net/kml/2.2"}
tree = ET.parse(ROOT / "roi" / "small_roi.kml")
coords_text = tree.find(".//kml:coordinates", ns).text.strip()
lonlat = []
for triplet in coords_text.split():
    lon, lat, *_ = triplet.split(",")
    lonlat.append((float(lon), float(lat)))

# ── Transform to RD New (official RDNAPTRANS2018 via pyproj) ─────────────
transformer = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:28992", always_xy=True)
xs, ys = transformer.transform([c[0] for c in lonlat], [c[1] for c in lonlat])
polygon = Polygon(zip(xs, ys))
roi = gpd.GeoDataFrame(geometry=[polygon], crs="EPSG:28992")

# ── Read, clip, save ────────────────────────────────────────────────────
gdf = gpd.read_file(ROOT / "storm_data" / "bomen_denhaag.gpkg")
clipped = gpd.clip(gdf, roi)
print(f"Original: {len(gdf):,}  →  Clipped: {len(clipped):,}")

out_path = ROOT / "input" / "bomen_denhaag_roi.gpkg"
clipped.to_file(out_path, driver="GPKG")
print(f"Saved → {out_path}")
