#!/usr/bin/env python3
"""Build per-wind-direction OpenFOAM cases with the domain aligned to wind.

For a meteorological wind direction DD, the wind blows toward DD+180 degrees
clockwise from north.  In EPSG:28992 (+x east, +y north), that flow vector has
angle (270 - DD) degrees CCW from +x.  We rotate the geometry by:

    theta_deg = DD - 270

so the flow vector becomes parallel to the rotated +x axis, and the OpenFOAM
ABL inlet can remain flowDir (1 0 0).
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import shutil
import sys
import time
from pathlib import Path

import numpy as np

import build_mesh_case as bmc
import compute_domain_sizing as cds


ROI_BASE = Path("/scratch/hongyuye")
SETUP = Path("/scratch/hongyuye/roi_cfd_setup")
PYTHON_HPC = "/scratch/hongyuye/envs/sam3d-objects/bin/python3"
UREF = 15.2850
Z0 = 0.03
KAPPA = 0.41
CMU = 0.09


def theta_for_dd(dd: int) -> float:
    return float(dd - 270)


def read_roi_inputs(n: int):
    of = ROI_BASE / f"roi{n}" / "openfoam"
    tri = of / "constant" / "triSurface"
    bld = tri / f"buildings_roi{n}.stl"
    grd = tri / f"ground_roi{n}.stl"
    crowns = sorted(glob.glob(str(tri / "crown_*.stl")))
    lad_csv = of / "lad_summary.csv"

    b_bb = cds.read_stl_bbox(str(bld))
    if b_bb is None:
        raise RuntimeError(f"could not read {bld}")
    fallback = (0.5 * (b_bb[0] + b_bb[1]), 0.5 * (b_bb[2] + b_bb[3]))
    cx, cy = cds.get_roi_centre_from_lad(str(lad_csv), fallback_xy=fallback)
    g_bb = cds.read_stl_bbox(str(grd))
    if g_bb is None:
        raise RuntimeError(f"could not read {grd}")
    return of, tri, bld, grd, crowns, b_bb, g_bb, cx, cy


def make_plan(n: int, dd: int) -> dict:
    theta_deg = theta_for_dd(dd)
    theta = math.radians(theta_deg)
    of, tri, bld, grd, crowns, b_bb, g_bb, cx, cy = read_roi_inputs(n)

    print(f"[roi{n} DD{dd}] sizing: theta={theta_deg:+.1f} deg, centre=({cx:.3f},{cy:.3f})")
    b_rot, _ = cds.union_rotated_bbox([str(bld)], cx, cy, theta)
    c_rot, n_ok = cds.union_rotated_bbox(crowns, cx, cy, theta)

    plan = cds.design_domain(
        b_rot,
        c_rot,
        g_bb[4],
        g_bb[5],
        cx,
        cy,
        cds.DX_PER_ROI[n],
        cds.TARGET_CELLS_PER_ROI[n],
    )
    plan.update(
        {
            "roi": n,
            "dd_met": dd,
            "theta_deg": theta_deg,
            "roi_centre_epsg28992": [cx, cy],
            "dx_target": cds.DX_PER_ROI[n],
            "target_cells": cds.TARGET_CELLS_PER_ROI[n],
            "n_crowns": len(crowns),
            "n_crowns_ok": n_ok,
            "building_bbox_epsg28992": list(b_bb),
            "ground_z_range": [g_bb[4], g_bb[5]],
        }
    )

    out_json = SETUP / f"sizing_DD{dd}_roi{n}.json"
    out_txt = SETUP / f"sizing_DD{dd}_roi{n}.txt"
    out_json.write_text(json.dumps(plan, indent=2))
    d = plan["domain"]
    c = plan["cells"]
    out_txt.write_text(
        "\n".join(
            [
                f"=== ROI {n} DD{dd} domain sizing ===",
                f"theta_deg: {theta_deg:+.1f}",
                f"roi centre EPSG: ({cx:.3f}, {cy:.3f})",
                f"domain x: {d['x']} Lx={d['Lx']:.1f}",
                f"domain y: {d['y']} Ly={d['Ly']:.1f}",
                f"domain z: {d['z']} Lz={d['Lz']:.1f}",
                f"cells: {c['Nx']} x {c['Ny']} x {c['Nz']} = {c['total']:,}",
                f"z_ref_ground: {plan['z_ref_ground']:.6f}",
                f"blockage_ratio: {100 * plan['blockage_ratio']:.3f}%",
                "",
            ]
        )
    )
    return plan


def copy_if_exists(src: Path, dst: Path):
    if src.is_dir():
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst)
    elif src.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def write_decompose_cp(case_dir: Path):
    body = bmc.FOAM_HEADER.format(fclass="dictionary", obj="decomposeParDict")
    body += "\nnumberOfSubdomains  48;\nmethod              scotch;\n"
    (case_dir / "system" / "decomposeParDict.cp").write_text(body)
    (case_dir / "system" / "decomposeParDict").write_text(body)


def write_abl_conditions(case_dir: Path, plan: dict):
    zmin = plan["domain"]["z"][0]
    zground = plan["z_ref_ground"]
    zref = zground - zmin + 10.0
    ustar = KAPPA * UREF / math.log((zref + Z0) / Z0)
    kval = ustar * ustar / math.sqrt(CMU)
    eps = ustar**3 / (KAPPA * (zref + Z0))

    inc = case_dir / "0" / "include"
    inc.mkdir(parents=True, exist_ok=True)
    (inc / "ABLConditions").write_text(
        f"""// ABL conditions for DD={plan['dd_met']} deg.
// Domain is rotated theta={plan['theta_deg']:+.1f} deg, so wind is parallel to +x.
flowDir          (1 0 0);
zDir             (0 0 1);
Uref             {UREF:.4f};
// OpenFOAM v2312 uses height relative to the inlet patch minimum z.
// Zref = DTM_z_max - blockMesh_Zmin + 10 m
//      = {zground:.15g} - ({zmin:.15g}) + 10 = {zref:.15g}.
Zref             {zref:.15g};
z0               uniform {Z0};
d                uniform 0.0;
kappa            {KAPPA};
Cmu              {CMU};

// Derived:
//   uStar   = {ustar:.9g} m/s
//   k_ABL   = {kval:.9g} m2/s2
//   epsilon = {eps:.9g} m2/s3 at corrected Zref
"""
    )
    return zref, ustar, kval, eps


def write_initial_fields(case_dir: Path, n: int, dd: int, kval: float, eps: float):
    bld = f"buildings_roi{n}"
    grd = f"ground_roi{n}"
    zero = case_dir / "0"
    zero.mkdir(exist_ok=True)

    (zero / "U").write_text(
        f"""FoamFile
{{
    version     2.0;
    format      ascii;
    class       volVectorField;
    object      U;
}}
// Scenario: S3_WSW2 | Uref={UREF:.4f} m/s | DD={dd} deg | rotated domain, flowDir=(1,0,0)
dimensions      [0 1 -1 0 0 0 0];
internalField   uniform (0 0 0);

boundaryField
{{
    inlet
    {{
        type            atmBoundaryLayerInletVelocity;
        #include        "include/ABLConditions"
        value           uniform (0 0 0);
    }}
    outlet
    {{
        type            inletOutlet;
        inletValue      uniform (0 0 0);
        value           uniform (0 0 0);
    }}
    ground
    {{
        type            noSlip;
    }}
    top
    {{
        type            slip;
    }}
    sides
    {{
        type            symmetry;
    }}
    {bld}
    {{
        type            noSlip;
    }}
    {grd}
    {{
        type            noSlip;
    }}
}}
"""
    )

    (zero / "k").write_text(
        f"""FoamFile
{{
    version     2.0;
    format      ascii;
    class       volScalarField;
    object      k;
}}
// Scenario: S3_WSW2 | k_ABL = uStar^2/sqrt(Cmu) = {kval:.6g} m2/s2
dimensions      [0 2 -2 0 0 0 0];
internalField   uniform {kval:.9g};

boundaryField
{{
    inlet
    {{
        type            atmBoundaryLayerInletK;
        #include        "include/ABLConditions"
        value           uniform {kval:.9g};
    }}
    outlet
    {{
        type            inletOutlet;
        inletValue      uniform {kval:.9g};
        value           uniform {kval:.9g};
    }}
    ground
    {{
        type            kqRWallFunction;
        value           uniform {kval:.9g};
    }}
    top
    {{
        type            slip;
    }}
    sides
    {{
        type            symmetry;
    }}
    {bld}
    {{
        type            kqRWallFunction;
        value           uniform {kval:.9g};
    }}
    {grd}
    {{
        type            kqRWallFunction;
        value           uniform {kval:.9g};
    }}
}}
"""
    )

    (zero / "epsilon").write_text(
        f"""FoamFile
{{
    version     2.0;
    format      ascii;
    class       volScalarField;
    object      epsilon;
}}
// Scenario: S3_WSW2 | epsilon(corrected Zref) = {eps:.6g} m2/s3
dimensions      [0 2 -3 0 0 0 0];
internalField   uniform {eps:.9g};

boundaryField
{{
    inlet
    {{
        type            atmBoundaryLayerInletEpsilon;
        #include        "include/ABLConditions"
        value           uniform {eps:.9g};
    }}
    outlet
    {{
        type            inletOutlet;
        inletValue      uniform {eps:.9g};
        value           uniform {eps:.9g};
    }}
    ground
    {{
        type            epsilonWallFunction;
        value           uniform {eps:.9g};
    }}
    top
    {{
        type            slip;
    }}
    sides
    {{
        type            symmetry;
    }}
    {bld}
    {{
        type            epsilonWallFunction;
        value           uniform {eps:.9g};
    }}
    {grd}
    {{
        type            epsilonWallFunction;
        value           uniform {eps:.9g};
    }}
}}
"""
    )

    (zero / "nut").write_text(
        f"""FoamFile
{{
    version     2.0;
    format      ascii;
    class       volScalarField;
    object      nut;
}}
// Scenario: S3_WSW2 | z0_cfd = {Z0} m
dimensions      [0 2 -1 0 0 0 0];
internalField   uniform 0;

boundaryField
{{
    inlet
    {{
        type            calculated;
        value           uniform 0;
    }}
    outlet
    {{
        type            calculated;
        value           uniform 0;
    }}
    ground
    {{
        type            atmNutkWallFunction;
        z0              uniform {Z0};
        value           uniform 0;
    }}
    top
    {{
        type            calculated;
        value           uniform 0;
    }}
    sides
    {{
        type            symmetry;
    }}
    {bld}
    {{
        type            nutkWallFunction;
        value           uniform 0;
    }}
    {grd}
    {{
        type            atmNutkWallFunction;
        z0              uniform {Z0};
        value           uniform 0;
    }}
}}
"""
    )

    (zero / "p").write_text(
        f"""FoamFile
{{
    version     2.0;
    format      ascii;
    class       volScalarField;
    object      p;
}}
// Kinematic pressure p/rho
dimensions      [0 2 -2 0 0 0 0];
internalField   uniform 0;

boundaryField
{{
    inlet
    {{
        type            zeroGradient;
    }}
    outlet
    {{
        type            fixedValue;
        value           uniform 0;
    }}
    ground
    {{
        type            zeroGradient;
    }}
    top
    {{
        type            zeroGradient;
    }}
    sides
    {{
        type            symmetry;
    }}
    {bld}
    {{
        type            zeroGradient;
    }}
    {grd}
    {{
        type            zeroGradient;
    }}
}}
"""
    )


def patch_text_file(path: Path, replacements: dict[str, str]):
    txt = path.read_text()
    for old, new in replacements.items():
        txt = txt.replace(old, new)
    path.write_text(txt)


def patch_submit_scripts(case_dir: Path, n: int, dd: int):
    mesh = case_dir / "submit_mesh_cp.sh"
    solve = case_dir / "submit_solve_cp.sh"
    post = case_dir / "submit_postproc_cp.sh"

    for p in (mesh, solve, post):
        txt = p.read_text()
        txt = re.sub(r"#SBATCH --job-name=\S+", f"#SBATCH --job-name={p.stem[:4]}R{n}D{dd}", txt)
        txt = txt.replace("visual partition (32 cores, 4h max)", "compute-p1 partition (48 cores, 8h max)")
        txt = txt.replace("visual, 32 cores", "compute-p1, 48 cores")
        txt = txt.replace("visual, 32 subdomains", "compute-p1, 48 subdomains")
        txt = txt.replace("Uses system/decomposeParDict.cp (32 subdomains).", "Uses system/decomposeParDict.cp (48 subdomains).")
        txt = txt.replace("If endTime is not reached in 4h", "If endTime is not reached in 8h")
        p.write_text(txt)

    txt = post.read_text()
    txt = re.sub(r"CASE=/scratch/hongyuye/roi\d+/openfoam/case_rot", f"CASE={case_dir}", txt)
    txt = re.sub(r"export ROI_NAME=roi\d+", f"export ROI_NAME=roi{n}_DD{dd}", txt)
    post.write_text(txt)


def make_case(n: int, dd: int, force: bool = False) -> Path:
    t0 = time.time()
    plan = make_plan(n, dd)
    theta = plan["theta_deg"]
    cx, cy = plan["roi_centre_epsg28992"]
    src_case = ROI_BASE / f"roi{n}" / "openfoam" / "case_rot"
    case_dir = ROI_BASE / f"roi{n}" / "openfoam" / f"case_rot_DD{dd}"

    if case_dir.exists():
        if not force:
            print(f"[roi{n} DD{dd}] exists, leaving in place: {case_dir}")
            return case_dir
        shutil.rmtree(case_dir)

    print(f"[roi{n} DD{dd}] creating {case_dir}")
    (case_dir / "system").mkdir(parents=True)
    (case_dir / "constant" / "triSurface").mkdir(parents=True)

    # Transform STLs into the wind-aligned coordinate system.
    src_tri = ROI_BASE / f"roi{n}" / "openfoam" / "constant" / "triSurface"
    dst_tri = case_dir / "constant" / "triSurface"
    stls = [src_tri / f"buildings_roi{n}.stl", src_tri / f"ground_roi{n}.stl"]
    stls.extend(Path(p) for p in sorted(glob.glob(str(src_tri / "crown_*.stl"))))
    for i, stl in enumerate(stls, 1):
        bmc.transform_stl(str(stl), str(dst_tri / stl.name), cx, cy, theta)
        if i % 100 == 0 or i == len(stls):
            print(f"  transformed {i}/{len(stls)} STLs")

    crown_ids = sorted(Path(p).stem for p in glob.glob(str(dst_tri / "crown_*.stl")))
    bmc.write_blockmesh(n, plan, str(case_dir))
    # Correct the fixed comment in the reused writer.
    block = case_dir / "system" / "blockMeshDict"
    block.write_text(
        block.read_text().replace(
            "rotated -10 deg w.r.t. EPSG:28992",
            f"rotated {theta:+.1f} deg w.r.t. EPSG:28992 for DD={dd}",
        )
    )
    bmc.write_snappy(n, plan, str(case_dir), crown_ids)
    bmc.write_surface_feature_extract(n, str(case_dir))
    bmc.write_toposet_rebuild(str(case_dir))
    bmc.write_build_allcrowns(str(case_dir))

    # Copy solver/system support from the validated DD260 case.
    for name in ("controlDict", "fvSchemes", "fvSolution", "sampleDict"):
        copy_if_exists(src_case / "system" / name, case_dir / "system" / name)
    write_decompose_cp(case_dir)

    for name in ("transportProperties", "turbulenceProperties", "fvOptions"):
        copy_if_exists(src_case / "constant" / name, case_dir / "constant" / name)

    for name in ("submit_mesh_cp.sh", "submit_solve_cp.sh", "submit_postproc_cp.sh"):
        copy_if_exists(src_case / name, case_dir / name)
        os.chmod(case_dir / name, 0o755)
    patch_submit_scripts(case_dir, n, dd)

    copy_if_exists(src_case / "plot_pedestrian_rot.py", case_dir / "plot_pedestrian_rot.py")
    plot = case_dir / "plot_pedestrian_rot.py"
    plot.write_text(re.sub(r"DD\s*=\s*260", f"DD   = {dd}", plot.read_text()))
    os.chmod(plot, 0o755)

    zref, ustar, kval, eps = write_abl_conditions(case_dir, plan)
    write_initial_fields(case_dir, n, dd, kval, eps)

    (case_dir / f"case_rot_DD{dd}.foam").write_text("")
    print(
        f"[roi{n} DD{dd}] ready in {time.time() - t0:.1f}s | "
        f"theta={theta:+.1f}, Zref={zref:.6f}, k={kval:.6g}, eps={eps:.6g}"
    )
    return case_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dds", nargs="+", type=int, default=[220, 300])
    ap.add_argument("--rois", nargs="+", type=int, default=[1, 2, 3])
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    for dd in args.dds:
        if dd not in (220, 300):
            raise SystemExit(f"Unexpected DD {dd}; edit script if intentional.")
        for n in args.rois:
            make_case(n, dd, force=args.force)


if __name__ == "__main__":
    main()
