#!/usr/bin/env python3
import json
import math
from pathlib import Path

import pandas as pd


BASE = Path("/scratch/hongyuye/roi_cfd_setup")
INPUT_DIR = BASE / "wind_extraction_heights" / "rois"
OUT_DIR = BASE / "wind_extraction_heights"
DDS = {
    220: "sizing_DD220_roi{roi}.json",
    260: "sizing_roi{roi}.json",
    300: "sizing_DD300_roi{roi}.json",
}


def load_plan(roi: int, dd: int) -> dict:
    return json.loads((BASE / DDS[dd].format(roi=roi)).read_text())


def transform_xy(x, y, cx, cy, theta_deg):
    theta = math.radians(theta_deg)
    dx = x - cx
    dy = y - cy
    xr = math.cos(theta) * dx - math.sin(theta) * dy
    yr = math.sin(theta) * dx + math.cos(theta) * dy
    return xr, yr


def main():
    rows = []
    summaries = []
    for roi in (1, 2, 3):
        df = pd.read_csv(INPUT_DIR / f"roi{roi}_wind_extraction_heights.csv")
        for dd in (220, 260, 300):
            plan = load_plan(roi, dd)
            cx, cy = plan["roi_centre_epsg28992"]
            dom = plan["domain"]
            xr, yr = transform_xy(df["x"], df["y"], cx, cy, plan["theta_deg"])
            zr = df["wind_extraction_abs_z_m"]
            margin_xmin = xr - dom["x"][0]
            margin_xmax = dom["x"][1] - xr
            margin_ymin = yr - dom["y"][0]
            margin_ymax = dom["y"][1] - yr
            margin_zmin = zr - dom["z"][0]
            margin_zmax = dom["z"][1] - zr
            min_margin = pd.concat(
                [margin_xmin, margin_xmax, margin_ymin, margin_ymax, margin_zmin, margin_zmax],
                axis=1,
            ).min(axis=1)
            inside = min_margin >= 0

            out = df.copy()
            out["dd"] = dd
            out["theta_deg"] = plan["theta_deg"]
            out["roi_centre_x"] = cx
            out["roi_centre_y"] = cy
            out["cfd_x"] = xr
            out["cfd_y"] = yr
            out["cfd_z"] = zr
            out["inside_cfd_domain"] = inside
            out["min_domain_margin_m"] = min_margin
            out["margin_xmin_m"] = margin_xmin
            out["margin_xmax_m"] = margin_xmax
            out["margin_ymin_m"] = margin_ymin
            out["margin_ymax_m"] = margin_ymax
            out["margin_zmin_m"] = margin_zmin
            out["margin_zmax_m"] = margin_zmax
            rows.append(out)

            summaries.append(
                {
                    "roi": f"roi{roi}",
                    "dd": dd,
                    "n_points": len(df),
                    "n_inside_cfd_domain": int(inside.sum()),
                    "n_outside_cfd_domain": int((~inside).sum()),
                    "min_margin_m": float(min_margin.min()),
                    "cfd_x_min": float(xr.min()),
                    "cfd_x_max": float(xr.max()),
                    "cfd_y_min": float(yr.min()),
                    "cfd_y_max": float(yr.max()),
                    "cfd_z_min": float(zr.min()),
                    "cfd_z_max": float(zr.max()),
                }
            )

    all_points = pd.concat(rows, ignore_index=True)
    summary = pd.DataFrame(summaries)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_points.to_csv(OUT_DIR / "wind_extraction_point_validation.csv", index=False)
    summary.to_csv(OUT_DIR / "wind_extraction_point_validation_summary.csv", index=False)
    print(summary.to_string(index=False))
    print(f"\nwrote {OUT_DIR / 'wind_extraction_point_validation.csv'}")
    print(f"wrote {OUT_DIR / 'wind_extraction_point_validation_summary.csv'}")


if __name__ == "__main__":
    main()
