#!/usr/bin/env python3
"""
Build a mesh-only OpenFOAM case for a given ROI under
  /scratch/hongyuye/roi{N}/openfoam/case_rot/
using sizing JSON written by compute_domain_sizing.py.

Steps performed (per ROI):
  1. Mkdir case skeleton (system/, constant/triSurface/)
  2. Transform every STL from EPSG:28992 to ROI-centred rotated frame
     (rotate -10 deg about ROI centre, then translate so centre = origin).
     Same operation applied to triangle normals.
  3. Write system/blockMeshDict (per sizing)
  4. Write system/snappyHexMeshDict with geometry + refinementSurfaces
     for all crown_*.stl, plus buildings_roi{N} and ground_roi{N}.
  5. Write system/surfaceFeatureExtractDict (buildings only)
  6. Write minimal system/{controlDict, fvSchemes, fvSolution,
     decomposeParDict.visual, meshQualityDict}
  7. Write build_allcrowns_from_stls.py adapted for this case path
  8. Write system/topoSetDict.allCrownsRebuild
  9. Write submit_mesh_visual.sh

Run (login node):
  /scratch/hongyuye/envs/sam3d-objects/bin/python3 build_mesh_case.py 1
"""

import argparse
import glob
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import vtk
from vtk.util.numpy_support import vtk_to_numpy, numpy_to_vtk


SETUP = "/scratch/hongyuye/roi_cfd_setup"
ROI_BASE = "/scratch/hongyuye"
THETA_DEG = -10.0
PYTHON_HPC = "/scratch/hongyuye/envs/sam3d-objects/bin/python3"


# ============================================================
# STL transform
# ============================================================

def transform_stl(in_path, out_path, cx, cy, theta_deg):
    """Read STL with vtk, apply Translate(-cx,-cy,0) then RotateZ(theta_deg)
    via PostMultiply, write ASCII STL to out_path. ASCII output keeps the
    pipeline aligned with the reference case_rot triSurface format."""
    rd = vtk.vtkSTLReader()
    rd.SetFileName(in_path)
    rd.Update()

    trf = vtk.vtkTransform()
    trf.PostMultiply()
    trf.Translate(-cx, -cy, 0.0)
    trf.RotateZ(theta_deg)

    tf = vtk.vtkTransformPolyDataFilter()
    tf.SetInputConnection(rd.GetOutputPort())
    tf.SetTransform(trf)
    tf.Update()

    wr = vtk.vtkSTLWriter()
    wr.SetFileTypeToBinary()    # binary STL: snappy reads it, faster IO
    wr.SetInputConnection(tf.GetOutputPort())
    wr.SetFileName(out_path)
    ok = wr.Write()
    if ok != 1:
        raise RuntimeError(f"STL write failed: {out_path}")


def transform_all_stls(N, cx, cy, theta_deg, skip_if_present=True):
    src_dir = f"{ROI_BASE}/roi{N}/openfoam/constant/triSurface"
    dst_dir = f"{ROI_BASE}/roi{N}/openfoam/case_rot/constant/triSurface"
    os.makedirs(dst_dir, exist_ok=True)

    bld = f"{src_dir}/buildings_roi{N}.stl"
    grd = f"{src_dir}/ground_roi{N}.stl"
    crowns = sorted(glob.glob(f"{src_dir}/crown_*.stl"))

    bld_dst = f"{dst_dir}/buildings_roi{N}.stl"
    grd_dst = f"{dst_dir}/ground_roi{N}.stl"
    if skip_if_present and os.path.isfile(bld_dst) and os.path.isfile(grd_dst) \
            and len(glob.glob(f"{dst_dir}/crown_*.stl")) == len(crowns):
        print(f"  [transform] STLs already present in {dst_dir}, skipping")
        return dst_dir

    print(f"  buildings: {os.path.basename(bld)}")
    print(f"  ground:    {os.path.basename(grd)}")
    print(f"  crowns:    {len(crowns)}")

    t0 = time.time()
    print(f"  [transform] buildings ...", flush=True)
    transform_stl(bld, bld_dst, cx, cy, theta_deg)
    print(f"  [transform] ground (3M tris, ~1 min) ...", flush=True)
    transform_stl(grd, grd_dst, cx, cy, theta_deg)
    t1 = time.time(); print(f"    ground done in {t1-t0:.1f} s")

    print(f"  [transform] {len(crowns)} crowns ...", flush=True)
    for i, p in enumerate(crowns):
        out = f"{dst_dir}/{os.path.basename(p)}"
        transform_stl(p, out, cx, cy, theta_deg)
        if (i + 1) % 100 == 0 or (i + 1) == len(crowns):
            print(f"    {i+1}/{len(crowns)}  ({time.time()-t0:.1f}s)", flush=True)

    return dst_dir


# ============================================================
# Dict writers
# ============================================================

FOAM_HEADER = """/*--------------------------------*- C++ -*----------------------------------*\\
| =========                 |                                                 |
| \\\\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox           |
|  \\\\    /   O peration     | Version:  v2312                                 |
|   \\\\  /    A nd           |                                                 |
|    \\\\/     M anipulation  |                                                 |
\\*---------------------------------------------------------------------------*/
FoamFile
{{
    version     2.0;
    format      ascii;
    class       {fclass};
    object      {obj};
}}
// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //
"""


def write_blockmesh(N, plan, case_dir):
    d = plan["domain"]; c = plan["cells"]
    Xmin, Xmax = d["x"]; Ymin, Ymax = d["y"]; Zmin, Zmax = d["z"]
    Nx, Ny = c["Nx"], c["Ny"]
    Nz_b1, Nz_b2 = c["Nz_band1"], c["Nz_band2"]
    band1_top_z = c["band1_top_z"]
    Lz = d["Lz"]
    band1_frac_z = (band1_top_z - Zmin) / Lz
    band2_frac_z = 1.0 - band1_frac_z
    cell_frac_b1 = Nz_b1 / (Nz_b1 + Nz_b2)
    cell_frac_b2 = Nz_b2 / (Nz_b1 + Nz_b2)

    body = f"""{FOAM_HEADER.format(fclass='dictionary', obj='blockMeshDict')}
//
// AIJ-2008 / COST-732 / Franke-2007 compliant domain (auto-generated for roi{N})
// Coordinate system: ROI-centred, rotated -10 deg w.r.t. EPSG:28992.
//   +x = wind flow direction, +y = cross-wind, +z = vertical.
// Reference height H_max : {plan['H_max']:.2f} m
// Cell counts: {Nx} x {Ny} x {Nz_b1+Nz_b2}  =  {Nx*Ny*(Nz_b1+Nz_b2):,} base cells
// dx = dy = {c['dx']:.2f} m, z banding (split z={band1_top_z:.2f}):
//   band1 N={Nz_b1} grading 4   dz_first ~ {c['dz_first_band1']:.2f} m
//   band2 N={Nz_b2} grading 2   dz_first ~ {c['dz_first_band2']:.2f} m

scale   1;

vertices
(
    ( {Xmin:9.3f}  {Ymin:9.3f}  {Zmin:9.3f} )   // 0
    ( {Xmax:9.3f}  {Ymin:9.3f}  {Zmin:9.3f} )   // 1
    ( {Xmax:9.3f}  {Ymax:9.3f}  {Zmin:9.3f} )   // 2
    ( {Xmin:9.3f}  {Ymax:9.3f}  {Zmin:9.3f} )   // 3
    ( {Xmin:9.3f}  {Ymin:9.3f}  {Zmax:9.3f} )   // 4
    ( {Xmax:9.3f}  {Ymin:9.3f}  {Zmax:9.3f} )   // 5
    ( {Xmax:9.3f}  {Ymax:9.3f}  {Zmax:9.3f} )   // 6
    ( {Xmin:9.3f}  {Ymax:9.3f}  {Zmax:9.3f} )   // 7
);

blocks
(
    hex (0 1 2 3 4 5 6 7) ({Nx} {Ny} {Nz_b1+Nz_b2}) simpleGrading
    (
        1
        1
        (
            ({band1_frac_z:.5f} {cell_frac_b1:.5f} 4)
            ({band2_frac_z:.5f} {cell_frac_b2:.5f} 2)
        )
    )
);

edges
(
);

boundary
(
    inlet
    {{
        type patch;
        faces ( (0 3 7 4) );
    }}
    outlet
    {{
        type patch;
        faces ( (1 5 6 2) );
    }}
    ground
    {{
        type wall;
        faces ( (0 1 2 3) );
    }}
    top
    {{
        type patch;
        faces ( (4 7 6 5) );
    }}
    sides
    {{
        type symmetry;
        faces
        (
            (0 4 5 1)
            (3 2 6 7)
        );
    }}
);

mergePatchPairs
(
);
"""
    out = f"{case_dir}/system/blockMeshDict"
    Path(out).write_text(body)
    print(f"  wrote {out}")


def write_snappy(N, plan, case_dir, crown_ids):
    bld = f"buildings_roi{N}"
    grd = f"ground_roi{N}"
    loc = plan["locationInMesh"]

    head = FOAM_HEADER.format(fclass='dictionary', obj='snappyHexMeshDict')

    # geometry section
    geom = ["geometry", "{"]
    for nm, fn in [(bld, f"{bld}.stl"), (grd, f"{grd}.stl")]:
        geom += [f"    {nm}",
                 f"    {{",
                 f"        type triSurfaceMesh;",
                 f"        file \"{fn}\";",
                 f"    }}", ""]
    for cid in crown_ids:
        geom += [f"    {cid}",
                 f"    {{",
                 f"        type triSurfaceMesh;",
                 f"        file \"{cid}.stl\";",
                 f"    }}", ""]
    geom += ["}", ""]

    rs = ["    refinementSurfaces", "    {"]
    rs += [f"        {bld}",
           f"        {{",
           f"            level (2 3);",   # near-wall ~0.5 m (dx=4m) / 0.625 m (dx=5m)
           f"            patchInfo {{ type wall; }}",
           f"        }}", ""]
    rs += [f"        {grd}",
           f"        {{",
           f"            level (1 2);",   # ground refined to ~1 m near DTM surface
           f"            patchInfo {{ type wall; }}",
           f"        }}", ""]
    # NOTE: cellZone / cellZoneInside removed deliberately. The flood-fill
    # 'inside' test is unreliable for many small STLs and is the dominant
    # bottleneck (per-tree work x 1000+). The allCrowns cellZone is built
    # afterwards by build_allcrowns_from_stls.py (VTK enclose test) which
    # is more reliable. Keeping faceZone + faceType internal so snappy does
    # NOT subset cells on either side of the crown surface (trees stay as
    # internal face zones; the porous source acts on the cellZone).
    for cid in crown_ids:
        rs += [f"        {cid}",
               f"        {{",
               f"            level (2 3);",
               f"            faceZone   {cid}_faces;",
               f"            faceType   internal;",
               f"        }}", ""]
    rs += ["    }"]

    body = head + "\n".join(geom) + f"""

mergeTolerance 1e-6;

castellatedMesh true;
snap            true;
addLayers       false;

castellatedMeshControls
{{
    maxLocalCells   30000000;
    maxGlobalCells  80000000;
    minRefinementCells 10;
    nCellsBetweenLevels 4;
    resolveFeatureAngle 30;
    allowFreeStandingZoneFaces true;
    locationInMesh ({loc[0]:.4f} {loc[1]:.4f} {loc[2]:.4f});

    features
    (
        {{ file "{bld}.eMesh"; level 1; }}
    );

""" + "\n".join(rs) + """

    refinementRegions
    {
    }
}

snapControls
{
    nSmoothPatch    3;
    tolerance       2.0;
    nSolveIter      100;
    nRelaxIter      5;
    nFeatureSnapIter 10;
    implicitFeatureSnap false;
    explicitFeatureSnap true;
    multiRegionFeatureSnap false;
}

addLayersControls
{
    relativeSizes       true;
    expansionRatio      1.0;
    finalLayerThickness 0.3;
    minThickness        0.1;
    nGrow               0;
    featureAngle        60;
    nRelaxIter          3;
    nSmoothSurfaceNormals 1;
    nSmoothNormals      3;
    nSmoothThickness    10;
    maxFaceThicknessRatio 0.5;
    maxThicknessToMedialRatio 0.3;
    minMedialAxisAngle  90;
    nBufferCellsNoExtrude 0;
    nLayerIter          50;
    layers {}
}

meshQualityControls
{
    maxNonOrtho     65;
    maxBoundarySkewness 20;
    maxInternalSkewness 4;
    maxConcave      80;
    minVol          1e-13;
    minTetQuality   -1e30;
    minArea         -1;
    minTwist        0.02;
    minDeterminant  0.001;
    minFaceWeight   0.02;
    minVolRatio     0.01;
    minTriangleTwist -1;
    nSmoothScale    4;
    errorReduction  0.75;

    relaxed
    {
        maxNonOrtho     75;
    }
}

// ************************************************************************* //
"""
    out = f"{case_dir}/system/snappyHexMeshDict"
    Path(out).write_text(body)
    print(f"  wrote {out}  (geometry triSurfaceMesh entries: {2 + len(crown_ids)})")


def write_surface_feature_extract(N, case_dir):
    bld = f"buildings_roi{N}"
    body = FOAM_HEADER.format(fclass='dictionary', obj='surfaceFeatureExtractDict')
    body += f"""
{bld}.stl
{{
    extractionMethod    extractFromSurface;
    extractFromSurfaceCoeffs
    {{
        includedAngle   150;
    }}
    writeObj            yes;
}}
"""
    Path(f"{case_dir}/system/surfaceFeatureExtractDict").write_text(body)


def write_decompose_par(case_dir):
    body = FOAM_HEADER.format(fclass='dictionary', obj='decomposeParDict')
    body += "\nnumberOfSubdomains  32;\nmethod              scotch;\n"
    Path(f"{case_dir}/system/decomposeParDict.visual").write_text(body)
    # also a default decomposeParDict that points to the same config
    Path(f"{case_dir}/system/decomposeParDict").write_text(body)


def write_control_dict(case_dir):
    """Minimal controlDict for mesh-only stage. Solver is set later."""
    body = FOAM_HEADER.format(fclass='dictionary', obj='controlDict')
    body += """
application     simpleFoam;
startFrom       startTime;
startTime       0;
stopAt          endTime;
endTime         0;
deltaT          1;
writeControl    timeStep;
writeInterval   1;
purgeWrite      0;
writeFormat     binary;
writePrecision  6;
writeCompression off;
timeFormat      general;
timePrecision   6;
runTimeModifiable yes;

functions
{
    writeCellCentres
    {
        type            writeCellCentres;
        libs            ("libfieldFunctionObjects.so");
        writeControl    onEnd;
    }
}
"""
    Path(f"{case_dir}/system/controlDict").write_text(body)


def write_fv_schemes(case_dir):
    body = FOAM_HEADER.format(fclass='dictionary', obj='fvSchemes')
    body += """
ddtSchemes      { default steadyState; }
gradSchemes     { default Gauss linear; }
divSchemes      { default Gauss linear; }
laplacianSchemes{ default Gauss linear corrected; }
interpolationSchemes { default linear; }
snGradSchemes   { default corrected; }
"""
    Path(f"{case_dir}/system/fvSchemes").write_text(body)


def write_fv_solution(case_dir):
    body = FOAM_HEADER.format(fclass='dictionary', obj='fvSolution')
    body += """
solvers
{
    p           { solver GAMG; smoother GaussSeidel; tolerance 1e-7; relTol 0.01; }
    "U|k|epsilon|omega" { solver smoothSolver; smoother GaussSeidel; tolerance 1e-8; relTol 0.1; }
}
SIMPLE { nNonOrthogonalCorrectors 0; }
"""
    Path(f"{case_dir}/system/fvSolution").write_text(body)


def write_toposet_rebuild(case_dir):
    body = FOAM_HEADER.format(fclass='dictionary', obj='topoSetDict')
    body += """
// Convert the cellSet 'allCrownsSet' (built by build_allcrowns_from_stls.py)
// into a cellZone 'allCrowns'. Replaces any stale zone of the same name.
actions
(
    {
        name    allCrowns;
        type    cellZoneSet;
        action  new;
        source  setToCellZone;
        sourceInfo { set allCrownsSet; }
    }
);
"""
    Path(f"{case_dir}/system/topoSetDict.allCrownsRebuild").write_text(body)


def write_build_allcrowns(case_dir):
    """Adapt /scratch/hongyuye/small_roi/openfoam/case_rot/build_allcrowns_from_stls.py
    by rewriting the hardcoded CASE path."""
    src = "/scratch/hongyuye/small_roi/openfoam/case_rot/build_allcrowns_from_stls.py"
    txt = Path(src).read_text()
    txt = txt.replace(
        'CASE = "/scratch/hongyuye/small_roi/openfoam/case_rot"',
        f'CASE = "{case_dir}"'
    )
    out = f"{case_dir}/build_allcrowns_from_stls.py"
    Path(out).write_text(txt)
    os.chmod(out, 0o755)
    print(f"  wrote {out}")


def write_submit_mesh(N, case_dir):
    body = f"""#!/bin/bash
#SBATCH --job-name=snapR{N}
#SBATCH --partition=visual
#SBATCH --nodes=1
#SBATCH --ntasks=32
#SBATCH --cpus-per-task=1
#SBATCH --time=04:00:00
#SBATCH --mem-per-cpu=5500M
#SBATCH --output=slurm-meshvis-%j.out
#SBATCH --error=slurm-meshvis-%j.err
# ---------------------------------------------------------------------------
# snappyHexMesh pipeline for roi{N}.
# Pipeline:
#   blockMesh
#   surfaceFeatureExtract           (buildings only)
#   decomposePar -force             (32 subdomains, scotch)
#   snappyHexMesh -parallel
#   reconstructParMesh -constant
#   writeCellCentres + foamToVTK    (cell-centre VTK for VTK enclose test)
#   build_allcrowns_from_stls.py    (writes constant/polyMesh/sets/allCrownsSet)
#   topoSet -dict topoSetDict.allCrownsRebuild   (cellZone allCrowns)
#   checkMesh
#   rm -rf processor*
# ---------------------------------------------------------------------------
set -eo pipefail
module load 2025 openmpi/4.1.7 openfoam/2312
source ${{FOAM_BASH:-/dev/null}} 2>/dev/null || true
cd $SLURM_SUBMIT_DIR

step() {{ echo ""; echo "[$(date '+%T')] === $1 ==="; }}
die()  {{ echo "FATAL: $1"; exit 1; }}

echo "========================================================"
echo "  Mesh job $SLURM_JOB_ID  (roi{N}, visual, 32 cores)"
echo "  $(date)"; echo "  Node: $(hostname)"
echo "========================================================"

# 0) Pre-flight
grep -q "^castellatedMesh.*true" system/snappyHexMeshDict || die "castellatedMesh != true"
N_CROWN_STL=$(ls constant/triSurface/crown_*.stl | wc -l)
N_CROWN_DICT=$(grep -cE '^\\s*crown_[0-9]+\\s*$' system/snappyHexMeshDict)
N_CROWN_DICT=$(( N_CROWN_DICT / 2 ))
echo "  STLs in triSurface/: $N_CROWN_STL"
echo "  crown_* blocks in dict (per section): $N_CROWN_DICT"
[ "$N_CROWN_STL" -eq "$N_CROWN_DICT" ] || die "STL count != crown blocks"
N_SUB=$(grep numberOfSubdomains system/decomposeParDict.visual | awk '{{print $2}}' | tr -d ';')
[ "$N_SUB" = "$SLURM_NTASKS" ] || die "decomposeParDict subdomains != ntasks"

# 1) Clean
step "Step 1: clean previous polyMesh + processor* + stale cell-centre fields"
rm -rf constant/polyMesh processor* VTK
rm -f 0/C 0/Cx 0/Cy 0/Cz constant/C constant/Cx constant/Cy constant/Cz

# 2) blockMesh
step "Step 2: blockMesh"
blockMesh > log.blockMesh 2>&1 || die "blockMesh failed"
grep "nCells:" log.blockMesh | head -1

# 3) surfaceFeatureExtract
step "Step 3: surfaceFeatureExtract"
surfaceFeatureExtract > log.surfaceFeatureExtract 2>&1 \\
    || die "surfaceFeatureExtract failed"

# 4) decomposePar
step "Step 4: decomposePar (visual, 32 subdomains)"
decomposePar -force -decomposeParDict system/decomposeParDict.visual \\
    > log.decomposePar 2>&1 || die "decomposePar failed"
ls -d processor* | wc -l | xargs -I{{}} echo "  processor dirs: {{}}"

# 5) snappyHexMesh
step "Step 5: snappyHexMesh ($SLURM_NTASKS cores) -- bulk of runtime"
T0=$(date +%s)
mpirun -np $SLURM_NTASKS snappyHexMesh -parallel -overwrite \\
       -decomposeParDict system/decomposeParDict.visual \\
       > log.snappyHexMesh 2>&1
RC=$?
T1=$(date +%s); MIN=$(( (T1-T0)/60 ))
echo "  exit code=$RC  elapsed=${{MIN}}min"
grep -E "cells:|Mesh OK" log.snappyHexMesh | tail -5
if grep -q "FOAM FATAL" log.snappyHexMesh; then
    grep -A3 "FOAM FATAL" log.snappyHexMesh | head -10
    die "snappyHexMesh FOAM FATAL"
fi

# 6) reconstructParMesh
step "Step 6: reconstructParMesh"
reconstructParMesh -constant > log.reconstructParMesh 2>&1 \\
    || die "reconstructParMesh failed"

# 7) writeCellCentres + foamToVTK (provide cell centre field for VTK enclose test)
step "Step 7: writeCellCentres + foamToVTK (cell-centre VTK)"
postProcess -func writeCellCentres -constant > log.writeCellCentres 2>&1 || true
foamToVTK -constant -fields '(C cellCentres)' > log.foamToVTK 2>&1 || \\
  foamToVTK -constant > log.foamToVTK 2>&1 || true
# foamToVTK in v2312 writes to VTK/<casename>_0/ — list whatever .vtu it produced
find VTK -name '*.vtu' 2>/dev/null | head -5 || true

# 8) Build allCrowns cellSet (VTK enclose test) then convert to cellZone
step "Step 8a: classify cells inside crown STLs (VTK)"
{PYTHON_HPC} build_allcrowns_from_stls.py 2>&1 | tee log.allCrownsClassify

step "Step 8b: topoSet (cellSet -> cellZone allCrowns)"
topoSet -dict system/topoSetDict.allCrownsRebuild > log.topoSet 2>&1 \\
    || echo "  WARNING: topoSet returned non-zero"
grep -cE "Applying source setToCellZone|cellZone allCrowns" log.topoSet | head -3

# 9) checkMesh
step "Step 9: checkMesh"
checkMesh -allGeometry -allTopology > log.checkMesh 2>&1 || true
grep -E "cells:|points:|faces:|Mesh OK|Failed" log.checkMesh | head -10

# 10) cleanup processor dirs (solver decomposes later)
step "Step 10: cleanup processor*"
rm -rf processor*

echo ""
echo "========================================================"
echo "  MESH DONE  (${{SECONDS}}s total)"
echo "========================================================"
"""
    out = f"{case_dir}/submit_mesh_visual.sh"
    Path(out).write_text(body)
    os.chmod(out, 0o755)
    print(f"  wrote {out}")


# ============================================================
# Main
# ============================================================

def main(N):
    sizing_json = f"{SETUP}/sizing_roi{N}.json"
    if not os.path.isfile(sizing_json):
        sys.exit(f"FATAL: sizing JSON missing: {sizing_json}\n"
                 f"  -> run compute_domain_sizing.py first")
    with open(sizing_json) as f:
        plan = json.load(f)
    cx, cy = plan["roi_centre_epsg28992"]
    case_dir = f"{ROI_BASE}/roi{N}/openfoam/case_rot"
    print(f"========== build_mesh_case ROI {N} ==========")
    print(f"  ROI centre (EPSG:28992): ({cx:.3f}, {cy:.3f})")
    print(f"  rotation: {plan['theta_deg']} deg")
    print(f"  case dir: {case_dir}")
    print(f"  H_max: {plan['H_max']:.2f} m")
    print(f"  domain (rotated, ROI-centred):")
    d = plan["domain"]
    print(f"    x: [{d['x'][0]:.1f}, {d['x'][1]:.1f}]")
    print(f"    y: [{d['y'][0]:.1f}, {d['y'][1]:.1f}]")
    print(f"    z: [{d['z'][0]:.1f}, {d['z'][1]:.1f}]")
    print(f"  cells: {plan['cells']['total']:,}")

    Path(f"{case_dir}/system").mkdir(parents=True, exist_ok=True)
    Path(f"{case_dir}/constant").mkdir(parents=True, exist_ok=True)

    # 1) STL transform (heaviest step)
    print("\n[step 1] STL transform (rotate -10 deg + translate to ROI-centred origin)")
    tri_dir = transform_all_stls(N, cx, cy, plan["theta_deg"])
    crown_ids = sorted(Path(p).stem for p in glob.glob(f"{tri_dir}/crown_*.stl"))
    print(f"  -> {len(crown_ids)} crown STLs in case triSurface/")

    # 2) blockMeshDict
    print("\n[step 2] blockMeshDict")
    write_blockmesh(N, plan, case_dir)

    # 3) snappyHexMeshDict
    print("\n[step 3] snappyHexMeshDict")
    write_snappy(N, plan, case_dir, crown_ids)

    # 4) surfaceFeatureExtractDict
    print("\n[step 4] surfaceFeatureExtractDict")
    write_surface_feature_extract(N, case_dir)

    # 5) decompose / control / schemes / solution / topoSet
    print("\n[step 5] decomposePar / controlDict / fvSchemes / fvSolution / topoSet")
    write_decompose_par(case_dir)
    write_control_dict(case_dir)
    write_fv_schemes(case_dir)
    write_fv_solution(case_dir)
    write_toposet_rebuild(case_dir)

    # 6) Copy transportProperties + turbulenceProperties (some FOAM utils want these)
    print("\n[step 6] transportProperties stub")
    body = FOAM_HEADER.format(fclass='dictionary', obj='transportProperties')
    body += "\ntransportModel  Newtonian;\nnu              nu [0 2 -1 0 0 0 0] 1.5e-05;\n"
    Path(f"{case_dir}/constant/transportProperties").write_text(body)
    body = FOAM_HEADER.format(fclass='dictionary', obj='turbulenceProperties')
    body += "\nsimulationType  RAS;\nRAS\n{\n    RASModel        kEpsilon;\n    turbulence      on;\n    printCoeffs     on;\n}\n"
    Path(f"{case_dir}/constant/turbulenceProperties").write_text(body)

    # 7) build_allcrowns_from_stls.py
    print("\n[step 7] build_allcrowns_from_stls.py")
    write_build_allcrowns(case_dir)

    # 8) Slurm submit
    print("\n[step 8] submit_mesh_visual.sh")
    write_submit_mesh(N, case_dir)

    # Empty .foam stub for paraview
    Path(f"{case_dir}/case_rot.foam").write_text("")

    print(f"\n[done] case ready: {case_dir}")
    print(f"       crown STLs: {len(crown_ids)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("roi", type=int, choices=[1, 2, 3])
    args = ap.parse_args()
    main(args.roi)
