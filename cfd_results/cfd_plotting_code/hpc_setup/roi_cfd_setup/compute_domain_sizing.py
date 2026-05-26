#!/usr/bin/env python3
"""
Compute AIJ-2008 / COST-732 / Franke-2007 compliant CFD domain sizing
for each ROI (roi1, roi2, roi3).

Inputs (per ROI):
  /scratch/hongyuye/roi{N}/openfoam/constant/triSurface/buildings_roi{N}.stl
  /scratch/hongyuye/roi{N}/openfoam/constant/triSurface/crown_*.stl  (just bbox)
  /scratch/hongyuye/roi{N}/openfoam/lad_summary.csv  (cx, cy, cz of tree centroids)

Outputs (per ROI):
  /scratch/hongyuye/roi_cfd_setup/sizing_roi{N}.txt   (human-readable)
  /scratch/hongyuye/roi_cfd_setup/sizing_roi{N}.json  (machine-readable)

Convention:
  - Original frame: EPSG:28992 (RD New) — +x East, +y North.
  - Rotation: domain rotated -10 deg (CW) about ROI centre to align
    +x with the wind vector (DD=260 deg meteorological -> wind blows
    +10 deg CCW from East in EPSG:28992; rotating geometry -10 deg
    aligns wind with +x).
  - Tallest reference H_max = max(building_top - ground_bottom,
                                  crown_top - ground_bottom).
  - AIJ rules (typical guidance):
      upstream    >= 5 * H_max
      downstream  >= 15 * H_max
      lateral     >= 5 * H_max  (each side)
      top         >= 5 * H_max  (above tallest)
  - Base mesh dx ~ dy ~ 4 m (uniform), z grading two-band:
      band 1 (near ground 0..H_max+10m): 40% cells, grading 4
      band 2 (above): 60% cells, grading 2
  - Target base cells <= 5e6.
"""

import csv
import glob
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import vtk
from vtk.util.numpy_support import vtk_to_numpy

ROIS = (1, 2, 3)
THETA_DEG = -10.0  # rotation about ROI centre to align +x with wind
H_MIN_REF = 15.0   # don't let H_max fall below this for sizing

# Per-ROI base spacing and target base-cell budget (option B)
DX_PER_ROI = {1: 5.0, 2: 4.0, 3: 4.0}
TARGET_CELLS_PER_ROI = {1: 8_000_000, 2: 5_000_000, 3: 5_000_000}

# Near-ground vertical resolution target (m).
# case_rot achieved ~0.7 m with band1 grading 4 over 30 m, 20 cells.
DZ_FIRST_TARGET = 0.7

ROI_BASE = "/scratch/hongyuye"
OUT = "/scratch/hongyuye/roi_cfd_setup"


def read_stl_bbox(path):
    """Return (xmin,xmax,ymin,ymax,zmin,zmax) of an STL using VTK."""
    rd = vtk.vtkSTLReader()
    rd.SetFileName(path)
    rd.Update()
    poly = rd.GetOutput()
    if poly is None or poly.GetNumberOfCells() == 0:
        return None
    return tuple(poly.GetBounds())  # xmin xmax ymin ymax zmin zmax


def rot_z(xy, theta_rad, cx, cy):
    """Rotate (N,2) array of (x,y) about (cx,cy) by theta_rad (CCW positive)."""
    c, s = math.cos(theta_rad), math.sin(theta_rad)
    dx = xy[:, 0] - cx
    dy = xy[:, 1] - cy
    xr = c * dx - s * dy + cx
    yr = s * dx + c * dy + cy
    return np.stack([xr, yr], axis=1)


def bbox_corners_xy(bb):
    """4 horizontal corners (z ignored) of an axis-aligned bbox."""
    xmin, xmax, ymin, ymax = bb[0], bb[1], bb[2], bb[3]
    return np.array([
        [xmin, ymin], [xmax, ymin], [xmax, ymax], [xmin, ymax]
    ], dtype=np.float64)


def union_rotated_bbox(stl_paths, cx, cy, theta_rad):
    """Read each STL bbox, rotate its 4 horizontal corners about (cx,cy) by theta,
    return the axis-aligned union bbox in the rotated frame as
    (Xmin,Xmax,Ymin,Ymax,Zmin,Zmax). Z is unaffected by rotation."""
    Xmin = Ymin = Zmin = math.inf
    Xmax = Ymax = Zmax = -math.inf
    n_ok = 0
    for p in stl_paths:
        bb = read_stl_bbox(p)
        if bb is None:
            continue
        corners = bbox_corners_xy(bb)
        rc = rot_z(corners, theta_rad, cx, cy)
        Xmin = min(Xmin, rc[:, 0].min()); Xmax = max(Xmax, rc[:, 0].max())
        Ymin = min(Ymin, rc[:, 1].min()); Ymax = max(Ymax, rc[:, 1].max())
        Zmin = min(Zmin, bb[4]);          Zmax = max(Zmax, bb[5])
        n_ok += 1
    if n_ok == 0:
        return None
    return (Xmin, Xmax, Ymin, Ymax, Zmin, Zmax), n_ok


def solve_band_cells(L, dz_first, grading):
    """Find smallest integer N such that the geometric-series band of total
    height L, with first cell ~dz_first and last/first ratio = grading,
    has dz_first[exact] <= dz_first(target). Returns N and the exact dz_first.

    For a band with N cells where dz_last/dz_first = grading:
      r = grading^(1/(N-1))
      sum = dz_first * (r^N - 1)/(r - 1) = L
      => dz_first(N) = L * (r - 1) / (r^N - 1)
    """
    if dz_first >= L:
        return 1, L
    N = 4
    while N < 500:
        r = grading ** (1.0 / (N - 1))
        dz0 = L * (r - 1.0) / (r ** N - 1.0)
        if dz0 <= dz_first:
            return N, dz0
        N += 1
    return N, dz0


def design_domain(b_rot, c_rot, ground_z_min, ground_z_max,
                  cx, cy, dx, target_cells):
    """Apply AIJ rules. b_rot, c_rot are union bboxes (X,Y,Z) in rotated frame
    (still in absolute EPSG:28992 horizontals). After sizing, translate horizontals
    so domain is ROI-centred at origin (subtract cx, cy).

    Returns dict with x/y/z extents and locationInMesh suggestion."""
    bXmin, bXmax, bYmin, bYmax, bZmin, bZmax = b_rot
    cXmin, cXmax, cYmin, cYmax, cZmin, cZmax = c_rot

    Xmin_obj = min(bXmin, cXmin)
    Xmax_obj = max(bXmax, cXmax)
    Ymin_obj = min(bYmin, cYmin)
    Ymax_obj = max(bYmax, cYmax)
    Zmax_obj = max(bZmax, cZmax)

    # Reference height: tallest object above ground (z_ref_ground = ground top).
    z_ref_ground = ground_z_max
    H_build = max(0.0, bZmax - z_ref_ground)
    H_crown = max(0.0, cZmax - z_ref_ground)
    H_max = max(H_build, H_crown, H_MIN_REF)

    # AIJ multipliers
    upstream_pad   = 5.0  * H_max
    downstream_pad = 15.0 * H_max
    lateral_pad    = 5.0  * H_max
    top_pad        = 5.0  * H_max
    bottom_pad     = 5.0

    Xmin = Xmin_obj - upstream_pad
    Xmax = Xmax_obj + downstream_pad
    Ymin = Ymin_obj - lateral_pad
    Ymax = Ymax_obj + lateral_pad
    Zmin = ground_z_min - bottom_pad
    Zmax = Zmax_obj + top_pad

    # Round outwards to multiples of dx for a clean blockMesh
    def floor_to(v, step): return math.floor(v / step) * step
    def ceil_to(v, step):  return math.ceil(v / step) * step
    Xmin = floor_to(Xmin, dx)
    Xmax = ceil_to(Xmax,  dx)
    Ymin = floor_to(Ymin, dx)
    Ymax = ceil_to(Ymax,  dx)
    Zmin = floor_to(Zmin, dx)
    Zmax = ceil_to(Zmax,  dx)

    Lx = Xmax - Xmin
    Ly = Ymax - Ymin
    Lz = Zmax - Zmin

    Nx = max(1, int(round(Lx / dx)))
    Ny = max(1, int(round(Ly / dx)))

    # ---------- Z banding (two bands) ----------
    # band1: from Zmin up to (z_ref_ground + H_max + 10), grading 4
    # band2: from there to Zmax, grading 2
    band1_top_z = z_ref_ground + H_max + 10.0
    band1_top_z = min(band1_top_z, Zmax - 4.0 * dx)  # leave room for band2
    band1_top_z = max(band1_top_z, Zmin + 20.0)      # min 20 m for band1
    H_band1 = band1_top_z - Zmin
    H_band2 = Zmax - band1_top_z
    band1_frac = H_band1 / Lz

    # Solve smallest N so first cell ~ DZ_FIRST_TARGET
    N1, dz_first_band1 = solve_band_cells(H_band1, DZ_FIRST_TARGET, 4.0)
    # band2 starts where band1 ends; first cell = dz_last_band1 = dz_first*4
    dz_first_band2 = dz_first_band1 * 4.0
    N2, _ = solve_band_cells(H_band2, dz_first_band2, 2.0)
    Nz = N1 + N2

    # If total cells over budget, coarsen by raising dz_first targets uniformly
    # using a binary search on dz_first scale factor.
    total = Nx * Ny * Nz
    scale = 1.0
    while total > target_cells and scale < 6.0:
        scale *= 1.15
        N1, dz0 = solve_band_cells(H_band1, DZ_FIRST_TARGET * scale, 4.0)
        N2, _ = solve_band_cells(H_band2, dz0 * 4.0, 2.0)
        Nz = N1 + N2
        total = Nx * Ny * Nz
    dz_first_band1_final = dz_first_band1 * scale
    dz_first_band2_final = dz_first_band2 * scale

    # If still way under budget, we accept it; do NOT refine further to keep solver fast.

    Nz_band1 = N1
    Nz_band2 = N2
    total_cells = Nx * Ny * Nz

    # Blockage ratio
    building_frontal = max(0.0, bZmax - z_ref_ground) * (bYmax - bYmin)
    inlet_area = Ly * Lz
    blockage = building_frontal / inlet_area if inlet_area > 0 else 0.0

    # Translate horizontals to ROI-centred frame (subtract cx, cy)
    Xmin_c = Xmin - cx; Xmax_c = Xmax - cx
    Ymin_c = Ymin - cy; Ymax_c = Ymax - cy

    # locationInMesh: upstream open spot, ROI-centred
    loc_x = Xmin_c + 50.0 + 0.123
    loc_y = 0.0 + 0.456
    loc_z = z_ref_ground + 0.5 * H_max + 0.789

    return {
        "H_max": H_max,
        "H_build": H_build,
        "H_crown": H_crown,
        "z_ref_ground": z_ref_ground,
        "object_bbox_rot_centred": {
            "x": [Xmin_obj - cx, Xmax_obj - cx],
            "y": [Ymin_obj - cy, Ymax_obj - cy],
            "z_top": Zmax_obj,
        },
        "object_bbox_rot_absolute": {
            "x": [Xmin_obj, Xmax_obj],
            "y": [Ymin_obj, Ymax_obj],
            "z_top": Zmax_obj,
        },
        "domain": {
            "x": [Xmin_c, Xmax_c],
            "y": [Ymin_c, Ymax_c],
            "z": [Zmin, Zmax],
            "Lx": Lx, "Ly": Ly, "Lz": Lz,
        },
        "domain_absolute": {
            "x": [Xmin, Xmax],
            "y": [Ymin, Ymax],
            "z": [Zmin, Zmax],
        },
        "cells": {
            "Nx": Nx, "Ny": Ny, "Nz": Nz,
            "Nz_band1": Nz_band1, "Nz_band2": Nz_band2,
            "band1_top_z": band1_top_z,
            "band1_frac_z": band1_frac,
            "dz_first_band1": dz_first_band1_final,
            "dz_first_band2": dz_first_band2_final,
            "total": total_cells,
            "dx": dx,
        },
        "blockage_ratio": blockage,
        "padding": {
            "upstream":   Xmin_obj - Xmin,
            "downstream": Xmax - Xmax_obj,
            "lateral_S":  Ymin_obj - Ymin,
            "lateral_N":  Ymax - Ymax_obj,
            "top":        Zmax - Zmax_obj,
            "bottom":     ground_z_min - Zmin,
        },
        "ratios_over_Hmax": {
            "upstream":   (Xmin_obj - Xmin) / H_max,
            "downstream": (Xmax - Xmax_obj) / H_max,
            "lateral_S":  (Ymin_obj - Ymin) / H_max,
            "lateral_N":  (Ymax - Ymax_obj) / H_max,
            "top":        (Zmax - Zmax_obj) / H_max,
        },
        "locationInMesh": [loc_x, loc_y, loc_z],
    }

    # Blockage ratio: building frontal area / inlet area
    # Use object bbox in rotated frame; building height as bZmax - ground_z_max
    building_frontal = max(0.0, bZmax - z_ref_ground) * (bYmax - bYmin)
    inlet_area = Ly * Lz
    blockage = building_frontal / inlet_area if inlet_area > 0 else 0.0

    # locationInMesh: upstream open spot
    loc_x = Xmin + 50.0
    loc_y = 0.5 * (Ymin + Ymax)
    loc_z = z_ref_ground + 0.5 * H_max  # above ground, below tallest
    # snap to non-aligned location to avoid landing on a cell face
    loc_x += 0.123
    loc_y += 0.456
    loc_z += 0.789

    return {
        "H_max": H_max,
        "H_build": H_build,
        "H_crown": H_crown,
        "z_ref_ground": z_ref_ground,
        "object_bbox_rot": {
            "x": [Xmin_obj, Xmax_obj],
            "y": [Ymin_obj, Ymax_obj],
            "z_top": Zmax_obj,
        },
        "domain": {
            "x": [Xmin, Xmax],
            "y": [Ymin, Ymax],
            "z": [Zmin, Zmax],
            "Lx": Lx, "Ly": Ly, "Lz": Lz,
        },
        "cells": {
            "Nx": Nx, "Ny": Ny, "Nz": Nz,
            "Nz_band1": Nz_band1, "Nz_band2": Nz_band2,
            "band1_frac_z": band1_frac,
            "total": total_cells,
        },
        "blockage_ratio": blockage,
        "padding": {
            "upstream":   Xmin_obj - Xmin,
            "downstream": Xmax - Xmax_obj,
            "lateral_S":  Ymin_obj - Ymin,
            "lateral_N":  Ymax - Ymax_obj,
            "top":        Zmax - Zmax_obj,
            "bottom":     ground_z_min - Zmin,
        },
        "ratios_over_Hmax": {
            "upstream":   (Xmin_obj - Xmin) / H_max,
            "downstream": (Xmax - Xmax_obj) / H_max,
            "lateral_S":  (Ymin_obj - Ymin) / H_max,
            "lateral_N":  (Ymax - Ymax_obj) / H_max,
            "top":        (Zmax - Zmax_obj) / H_max,
        },
        "locationInMesh": [loc_x, loc_y, loc_z],
    }


def get_roi_centre_from_lad(lad_csv, fallback_xy=None):
    """Read lad_summary.csv and return (cx, cy) = mean(cx, cy) of all trees."""
    cxs, cys = [], []
    with open(lad_csv, "r") as f:
        r = csv.DictReader(f)
        for row in r:
            try:
                cxs.append(float(row.get("cx", "")))
                cys.append(float(row.get("cy", "")))
            except (ValueError, TypeError):
                continue
    if not cxs:
        if fallback_xy is None:
            raise RuntimeError(f"no usable cx/cy in {lad_csv}")
        return fallback_xy
    return float(np.mean(cxs)), float(np.mean(cys))


def process_roi(N):
    t0 = time.time()
    of = f"{ROI_BASE}/roi{N}/openfoam"
    tri = f"{of}/constant/triSurface"
    bld_stl = f"{tri}/buildings_roi{N}.stl"
    grd_stl = f"{tri}/ground_roi{N}.stl"
    crown_stls = sorted(glob.glob(f"{tri}/crown_*.stl"))
    lad_csv = f"{of}/lad_summary.csv"

    print(f"\n========== roi{N} ==========")
    print(f"  buildings: {bld_stl}")
    print(f"  ground:    {grd_stl}")
    print(f"  crown STLs: {len(crown_stls)}")
    print(f"  lad_summary: {lad_csv}")

    # --- Building bbox in EPSG:28992 (unrotated) for ROI centre fallback
    print("[step] reading building STL bbox ...")
    b_bb = read_stl_bbox(bld_stl)
    if b_bb is None:
        raise RuntimeError(f"could not read {bld_stl}")
    print(f"  buildings bbox (EPSG:28992): "
          f"x[{b_bb[0]:.2f},{b_bb[1]:.2f}] y[{b_bb[2]:.2f},{b_bb[3]:.2f}] "
          f"z[{b_bb[4]:.2f},{b_bb[5]:.2f}]")

    # ROI centre: prefer lad_summary mean, fallback to building bbox centre
    bld_cx = 0.5 * (b_bb[0] + b_bb[1])
    bld_cy = 0.5 * (b_bb[2] + b_bb[3])
    try:
        cx, cy = get_roi_centre_from_lad(lad_csv, fallback_xy=(bld_cx, bld_cy))
        print(f"  ROI centre (lad mean): ({cx:.3f}, {cy:.3f}) EPSG:28992")
    except Exception as e:
        cx, cy = bld_cx, bld_cy
        print(f"  ROI centre (lad failed: {e}) -> building bbox centre: ({cx:.3f}, {cy:.3f})")

    theta = math.radians(THETA_DEG)

    # --- Rotated building bbox
    print("[step] rotating building bbox -10 deg ...")
    b_rot, _ = union_rotated_bbox([bld_stl], cx, cy, theta)
    print(f"  buildings rot bbox: x[{b_rot[0]:.2f},{b_rot[1]:.2f}] "
          f"y[{b_rot[2]:.2f},{b_rot[3]:.2f}] z[{b_rot[4]:.2f},{b_rot[5]:.2f}]")

    # --- Rotated crown union bbox (per-STL bbox rotated)
    print(f"[step] rotating {len(crown_stls)} crown bboxes ...")
    c_rot, n_crown_ok = union_rotated_bbox(crown_stls, cx, cy, theta)
    print(f"  crowns rot bbox: x[{c_rot[0]:.2f},{c_rot[1]:.2f}] "
          f"y[{c_rot[2]:.2f},{c_rot[3]:.2f}] z[{c_rot[4]:.2f},{c_rot[5]:.2f}]"
          f"  ({n_crown_ok}/{len(crown_stls)} OK)")

    # --- Ground z range (need only z; bbox is enough — read it)
    print("[step] reading ground STL bbox (this can take ~60s for ~3M tris) ...")
    g_bb = read_stl_bbox(grd_stl)
    print(f"  ground bbox z: [{g_bb[4]:.2f}, {g_bb[5]:.2f}]")
    ground_z_min, ground_z_max = g_bb[4], g_bb[5]

    dx = DX_PER_ROI[N]
    target_cells = TARGET_CELLS_PER_ROI[N]
    # --- Domain design
    plan = design_domain(b_rot, c_rot, ground_z_min, ground_z_max,
                         cx, cy, dx, target_cells)
    plan["roi"] = N
    plan["roi_centre_epsg28992"] = [cx, cy]
    plan["theta_deg"] = THETA_DEG
    plan["dx_target"] = dx
    plan["target_cells"] = target_cells
    plan["n_crowns"] = len(crown_stls)
    plan["building_bbox_epsg28992"] = list(b_bb)
    plan["ground_z_range"] = [ground_z_min, ground_z_max]

    # --- Pretty report
    rep_lines = []
    rep_lines.append(f"=== ROI {N} domain sizing report ===")
    rep_lines.append(f"ROI centre (EPSG:28992):   ({cx:.3f}, {cy:.3f})")
    rep_lines.append(f"Rotation:                  {THETA_DEG} deg about z (CW)")
    rep_lines.append(f"Crown STLs (input):        {len(crown_stls)}")
    rep_lines.append(f"H_max (sizing reference):  {plan['H_max']:.2f} m  "
                     f"(buildings={plan['H_build']:.2f}, crowns={plan['H_crown']:.2f}, "
                     f"floor={H_MIN_REF})")
    rep_lines.append(f"z_ref_ground (= ground_z_max): {plan['z_ref_ground']:.2f} m")
    rep_lines.append("")
    rep_lines.append("Object bbox (rotated, ROI-centred):")
    obc = plan["object_bbox_rot_centred"]
    rep_lines.append(f"  x: [{obc['x'][0]:.2f}, {obc['x'][1]:.2f}]")
    rep_lines.append(f"  y: [{obc['y'][0]:.2f}, {obc['y'][1]:.2f}]")
    rep_lines.append(f"  z_top: {obc['z_top']:.2f}")
    rep_lines.append("")
    rep_lines.append("Domain extents (ROI-centred, rotated frame):")
    d = plan["domain"]
    rep_lines.append(f"  x: [{d['x'][0]:.1f}, {d['x'][1]:.1f}]   Lx = {d['Lx']:.1f} m")
    rep_lines.append(f"  y: [{d['y'][0]:.1f}, {d['y'][1]:.1f}]   Ly = {d['Ly']:.1f} m")
    rep_lines.append(f"  z: [{d['z'][0]:.1f}, {d['z'][1]:.1f}]   Lz = {d['Lz']:.1f} m")
    rep_lines.append("")
    rep_lines.append("Padding (over object bbox) and ratio over H_max:")
    p = plan["padding"]; r = plan["ratios_over_Hmax"]
    rep_lines.append(f"  upstream:   {p['upstream']:.1f} m  ({r['upstream']:.2f} H)   "
                     f"[AIJ >= 5H]")
    rep_lines.append(f"  downstream: {p['downstream']:.1f} m  ({r['downstream']:.2f} H)   "
                     f"[AIJ >= 15H]")
    rep_lines.append(f"  lateral S:  {p['lateral_S']:.1f} m  ({r['lateral_S']:.2f} H)   "
                     f"[AIJ >= 5H]")
    rep_lines.append(f"  lateral N:  {p['lateral_N']:.1f} m  ({r['lateral_N']:.2f} H)")
    rep_lines.append(f"  top:        {p['top']:.1f} m  ({r['top']:.2f} H)        "
                     f"[AIJ >= 5H]")
    rep_lines.append(f"  bottom:     {p['bottom']:.1f} m")
    rep_lines.append("")
    rep_lines.append("Mesh:")
    c = plan["cells"]
    rep_lines.append(f"  dx = dy = {c['dx']} m (uniform)")
    rep_lines.append(f"  Nx x Ny x Nz = {c['Nx']} x {c['Ny']} x {c['Nz']}  =  {c['total']:,} base cells")
    rep_lines.append(f"  z banding (split at z={c['band1_top_z']:.1f} m):")
    rep_lines.append(f"    band1: Nz={c['Nz_band1']}  grading 4   "
                     f"dz_first ~ {c['dz_first_band1']:.2f} m   "
                     f"(near-ground ABL)")
    rep_lines.append(f"    band2: Nz={c['Nz_band2']}  grading 2   "
                     f"dz_first ~ {c['dz_first_band2']:.2f} m")
    rep_lines.append(f"  Target <= {target_cells:,}  -> "
                     f"{'OK' if c['total']<=target_cells else 'OVER'}")
    rep_lines.append("")
    rep_lines.append(f"Blockage ratio: {plan['blockage_ratio']*100:.2f}%   [AIJ <= 3% target]")
    rep_lines.append("")
    lim = plan["locationInMesh"]
    rep_lines.append(f"locationInMesh (rotated frame): "
                     f"({lim[0]:.3f} {lim[1]:.3f} {lim[2]:.3f})")
    rep_lines.append("")
    rep_lines.append(f"(processing took {time.time()-t0:.1f} s)")
    report = "\n".join(rep_lines)
    print()
    print(report)

    # --- Write outputs
    os.makedirs(OUT, exist_ok=True)
    with open(f"{OUT}/sizing_roi{N}.txt", "w") as f:
        f.write(report + "\n")
    with open(f"{OUT}/sizing_roi{N}.json", "w") as f:
        json.dump(plan, f, indent=2)
    print(f"[done] wrote {OUT}/sizing_roi{N}.txt and .json")

    return plan


def main():
    overall = {}
    for N in ROIS:
        overall[N] = process_roi(N)

    # Summary table
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"{'ROI':<5}{'Hmax':>8}{'Lx':>8}{'Ly':>8}{'Lz':>8}{'Nx':>6}{'Ny':>6}{'Nz':>5}"
          f"{'cells':>14}{'block':>9}")
    for N, p in overall.items():
        d = p["domain"]; c = p["cells"]
        print(f"roi{N:<2}"
              f"{p['H_max']:>8.1f}"
              f"{d['Lx']:>8.0f}"
              f"{d['Ly']:>8.0f}"
              f"{d['Lz']:>8.0f}"
              f"{c['Nx']:>6}"
              f"{c['Ny']:>6}"
              f"{c['Nz']:>5}"
              f"{c['total']:>14,}"
              f"{p['blockage_ratio']*100:>8.2f}%")


if __name__ == "__main__":
    main()
