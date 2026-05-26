#!/usr/bin/env python3
import json
import math
from pathlib import Path

import pandas as pd


BASE = Path("/scratch/hongyuye")
SETUP = BASE / "roi_cfd_setup"
POINT_DIR = SETUP / "wind_extraction_heights" / "rois"
PYTHON = BASE / "envs/sam3d-objects/bin/python3"
FIELDS = ("U", "p", "k", "epsilon", "nut")


def case_dir(roi: int, dd: int) -> Path:
    if dd == 260:
        return BASE / f"roi{roi}/openfoam/case_rot"
    return BASE / f"roi{roi}/openfoam/case_rot_DD{dd}"


def sizing_file(roi: int, dd: int) -> Path:
    if dd == 260:
        return SETUP / f"sizing_roi{roi}.json"
    return SETUP / f"sizing_DD{dd}_roi{roi}.json"


def transform_xy(x, y, cx, cy, theta_deg):
    theta = math.radians(theta_deg)
    dx = x - cx
    dy = y - cy
    xr = math.cos(theta) * dx - math.sin(theta) * dy
    yr = math.sin(theta) * dx + math.cos(theta) * dy
    return xr, yr


def write_sample_dict(path: Path, rows: pd.DataFrame, name: str):
    points = "\n".join(
        f"            ({r.cfd_x:.6f} {r.cfd_y:.6f} {r.cfd_z:.6f})"
        for r in rows.itertuples(index=False)
    )
    path.write_text(
        f"""FoamFile
{{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      sampleDict.windPoints;
}}

type            sets;
libs            (sampling);
writeControl    writeTime;
interpolationScheme cellPoint;
setFormat       raw;
fields          ({' '.join(FIELDS)});

sets
(
    {name}
    {{
        type    cloud;
        axis    xyz;
        points
        (
{points}
        );
    }}
);
"""
    )


def write_submit_script(path: Path, roi: int, dd: int, n_points: int):
    case = case_dir(roi, dd)
    path.write_text(
        f"""#!/bin/bash
#SBATCH --job-name=wpR{roi}D{dd}
#SBATCH --partition=compute-p1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=3800M
#SBATCH --time=01:00:00
#SBATCH --output=slurm-windpoints-%j.out
#SBATCH --error=slurm-windpoints-%j.err

set -euo pipefail
module purge
module load 2025 openmpi/4.1.7 openfoam/2312
source "$FOAM_BASH" 2>/dev/null || true

cd "{case}"
echo "[$(date +%T)] sampling roi{roi} DD{dd} ({n_points} points)"
postProcess -func sampleDict.windPoints -time 5000 > log.windPoints 2>&1
echo "[$(date +%T)] done"
find postProcessing -maxdepth 5 -type f -name '*windPoints*' -o -name '*wind_points*' | sort
"""
    )
    path.chmod(0o755)


def main():
    all_meta = []
    for roi in (1, 2, 3):
        source = pd.read_csv(POINT_DIR / f"roi{roi}_wind_extraction_heights.csv")
        for dd in (220, 260, 300):
            plan = json.loads(sizing_file(roi, dd).read_text())
            cx, cy = plan["roi_centre_epsg28992"]
            xr, yr = transform_xy(source["x"], source["y"], cx, cy, plan["theta_deg"])

            meta = source.copy()
            meta["dd"] = dd
            meta["theta_deg"] = plan["theta_deg"]
            meta["cfd_x"] = xr
            meta["cfd_y"] = yr
            meta["cfd_z"] = meta["wind_extraction_abs_z_m"]
            meta["point_index"] = range(len(meta))

            cdir = case_dir(roi, dd)
            meta_path = cdir / "wind_points_metadata.csv"
            meta.to_csv(meta_path, index=False)
            write_sample_dict(cdir / "system/sampleDict.windPoints", meta, "wind_points")
            write_submit_script(cdir / "submit_wind_points_cp.sh", roi, dd, len(meta))

            all_meta.append(meta.assign(case_dir=str(cdir)))
            print(f"wrote roi{roi} DD{dd}: {len(meta)} points -> {cdir}")

    out = SETUP / "wind_extraction_heights/wind_points_all_metadata.csv"
    pd.concat(all_meta, ignore_index=True).to_csv(out, index=False)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
