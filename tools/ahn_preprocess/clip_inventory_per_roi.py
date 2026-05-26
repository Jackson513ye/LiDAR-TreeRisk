"""
Clip the city-wide tree inventory (bomen_denhaag.gpkg) by each ROI polygon
and export per-ROI GeoJSON files for sat_pp.

Output: inventory/trees_roi{1,2,3}.geojson  (EPSG:28992)
"""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd

ROOT = Path("/Volumes/Elements/thesis_data")
INVENTORY = ROOT / "inventory" / "bomen_denhaag.gpkg"
ROI_DIR = ROOT / "ahn5" / "sat_input"
OUT_DIR = ROOT / "inventory"

ROIS = ["roi1", "roi2", "roi3"]


def main() -> None:
    print(f"Reading {INVENTORY.name} ...")
    gdf = gpd.read_file(INVENTORY)
    print(f"  {len(gdf):,} trees, CRS={gdf.crs}")

    for roi in ROIS:
        roi_geojson = ROI_DIR / f"{roi}_rd.geojson"
        roi_gdf = gpd.read_file(roi_geojson)
        if roi_gdf.crs is None or roi_gdf.crs.to_epsg() != 28992:
            roi_gdf = roi_gdf.set_crs("EPSG:28992", allow_override=True)

        clipped = gpd.clip(gdf, roi_gdf)
        out = OUT_DIR / f"trees_{roi}.geojson"
        if out.exists():
            out.unlink()
        clipped.to_file(out, driver="GeoJSON")
        print(f"  {roi}: {len(clipped):,} trees → {out.name}")


if __name__ == "__main__":
    main()
