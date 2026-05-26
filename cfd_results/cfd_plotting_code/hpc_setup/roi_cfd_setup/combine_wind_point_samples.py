#!/usr/bin/env python3
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


BASE = Path("/scratch/hongyuye")
SETUP = BASE / "roi_cfd_setup"
OUT_DIR = SETUP / "wind_extraction_heights"


def case_dir(roi: int, dd: int) -> Path:
    if dd == 260:
        return BASE / f"roi{roi}/openfoam/case_rot"
    return BASE / f"roi{roi}/openfoam/case_rot_DD{dd}"


def sizing_file(roi: int, dd: int) -> Path:
    if dd == 260:
        return SETUP / f"sizing_roi{roi}.json"
    return SETUP / f"sizing_DD{dd}_roi{roi}.json"


def meteo_from_to_deg(to_deg):
    return (to_deg + 180.0) % 360.0


def main():
    all_rows = []
    summary_rows = []
    for roi in (1, 2, 3):
        for dd in (220, 260, 300):
            cdir = case_dir(roi, dd)
            meta = pd.read_csv(cdir / "wind_points_metadata.csv")
            sample = cdir / "postProcessing/sampleDict.windPoints/5000/wind_points_epsilon_k_nut_p_U.xy"
            arr = np.loadtxt(sample)
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
            if len(arr) != len(meta):
                raise RuntimeError(f"{sample}: sampled {len(arr)} rows but metadata has {len(meta)}")
            if arr.shape[1] != 10:
                raise RuntimeError(f"{sample}: expected 10 columns, got {arr.shape[1]}")

            plan = json.loads(sizing_file(roi, dd).read_text())
            theta = math.radians(plan["theta_deg"])

            out = meta.copy()
            out["sample_cfd_x"] = arr[:, 0]
            out["sample_cfd_y"] = arr[:, 1]
            out["sample_cfd_z"] = arr[:, 2]
            out["epsilon"] = arr[:, 3]
            out["k"] = arr[:, 4]
            out["nut"] = arr[:, 5]
            out["p"] = arr[:, 6]
            out["Ux_cfd"] = arr[:, 7]
            out["Uy_cfd"] = arr[:, 8]
            out["Uz"] = arr[:, 9]

            # Inverse rotation from CFD frame to original EPSG:28992 axes.
            out["U_E"] = math.cos(theta) * out["Ux_cfd"] + math.sin(theta) * out["Uy_cfd"]
            out["U_N"] = -math.sin(theta) * out["Ux_cfd"] + math.cos(theta) * out["Uy_cfd"]
            out["U_Z"] = out["Uz"]
            out["U_horiz"] = np.hypot(out["U_E"], out["U_N"])
            out["U_mag_3d"] = np.sqrt(out["U_E"] ** 2 + out["U_N"] ** 2 + out["U_Z"] ** 2)
            out["wind_to_deg_from_north"] = (np.degrees(np.arctan2(out["U_E"], out["U_N"])) + 360.0) % 360.0
            out["wind_from_deg_meteo"] = meteo_from_to_deg(out["wind_to_deg_from_north"])
            out["sample_status"] = "ok"

            out_path = OUT_DIR / f"roi{roi}_DD{dd}_wind_point_samples.csv"
            out.to_csv(out_path, index=False)
            all_rows.append(out)

            summary_rows.append(
                {
                    "roi": f"roi{roi}",
                    "dd": dd,
                    "n_points": len(out),
                    "U_horiz_min": out["U_horiz"].min(),
                    "U_horiz_mean": out["U_horiz"].mean(),
                    "U_horiz_p50": out["U_horiz"].quantile(0.50),
                    "U_horiz_p95": out["U_horiz"].quantile(0.95),
                    "U_horiz_p99": out["U_horiz"].quantile(0.99),
                    "U_horiz_max": out["U_horiz"].max(),
                    "U_mag_3d_mean": out["U_mag_3d"].mean(),
                    "k_mean": out["k"].mean(),
                    "epsilon_mean": out["epsilon"].mean(),
                    "nut_mean": out["nut"].mean(),
                    "p_mean": out["p"].mean(),
                    "out_file": str(out_path),
                }
            )
            print(f"wrote {out_path} ({len(out)} rows)")

    all_df = pd.concat(all_rows, ignore_index=True)
    summary = pd.DataFrame(summary_rows)
    all_path = OUT_DIR / "all_roi_wind_point_samples.csv"
    summary_path = OUT_DIR / "wind_point_samples_summary.csv"
    all_df.to_csv(all_path, index=False)
    summary.to_csv(summary_path, index=False)
    print(f"wrote {all_path} ({len(all_df)} rows)")
    print(f"wrote {summary_path}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
