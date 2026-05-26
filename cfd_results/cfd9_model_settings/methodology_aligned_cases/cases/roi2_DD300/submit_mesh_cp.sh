#!/bin/bash
#SBATCH --job-name=meshR2D300
#SBATCH --partition=compute-p1
#SBATCH --nodes=1
#SBATCH --ntasks=48
#SBATCH --cpus-per-task=1
#SBATCH --time=08:00:00
#SBATCH --mem-per-cpu=3800M
#SBATCH --output=slurm-meshcp-%j.out
#SBATCH --error=slurm-meshcp-%j.err
# ---------------------------------------------------------------------------
# snappyHexMesh pipeline for roi1.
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
source ${FOAM_BASH:-/dev/null} 2>/dev/null || true
cd $SLURM_SUBMIT_DIR

step() { echo ""; echo "[$(date '+%T')] === $1 ==="; }
die()  { echo "FATAL: $1"; exit 1; }

echo "========================================================"
echo "  Mesh job $SLURM_JOB_ID  (roi2, compute-p1, 48 cores)"
echo "  $(date)"; echo "  Node: $(hostname)"
echo "========================================================"

# 0) Pre-flight
grep -q "^castellatedMesh.*true" system/snappyHexMeshDict || die "castellatedMesh != true"
N_CROWN_STL=$(ls constant/triSurface/crown_*.stl | wc -l)
N_CROWN_DICT=$(grep -cE '^\s*crown_[0-9]+\s*$' system/snappyHexMeshDict)
N_CROWN_DICT=$(( N_CROWN_DICT / 2 ))
echo "  STLs in triSurface/: $N_CROWN_STL"
echo "  crown_* blocks in dict (per section): $N_CROWN_DICT"
[ "$N_CROWN_STL" -eq "$N_CROWN_DICT" ] || die "STL count != crown blocks"
N_SUB=$(grep numberOfSubdomains system/decomposeParDict.cp | awk '{print $2}' | tr -d ';')
[ "$N_SUB" = "$SLURM_NTASKS" ] || die "decomposeParDict subdomains != ntasks"

# 1) Clean
step "Step 1: clean previous polyMesh + processor*"
rm -rf constant/polyMesh processor* VTK
rm -f 0/C 0/Cx 0/Cy 0/Cz constant/C constant/Cx constant/Cy constant/Cz

# 2) blockMesh
step "Step 2: blockMesh"
blockMesh > log.blockMesh 2>&1 || die "blockMesh failed"
grep "nCells:" log.blockMesh | head -1

# 3) surfaceFeatureExtract
step "Step 3: surfaceFeatureExtract"
surfaceFeatureExtract > log.surfaceFeatureExtract 2>&1 \
    || die "surfaceFeatureExtract failed"

# 4) decomposePar
step "Step 4: decomposePar (compute-p1, 48 subdomains)"
decomposePar -force -decomposeParDict system/decomposeParDict.cp \
    > log.decomposePar 2>&1 || die "decomposePar failed"
ls -d processor* | wc -l | xargs -I{} echo "  processor dirs: {}"

# 5) snappyHexMesh
step "Step 5: snappyHexMesh ($SLURM_NTASKS cores) -- bulk of runtime"
T0=$(date +%s)
mpirun -np $SLURM_NTASKS snappyHexMesh -parallel -overwrite \
       -decomposeParDict system/decomposeParDict.cp \
       > log.snappyHexMesh 2>&1
RC=$?
T1=$(date +%s); MIN=$(( (T1-T0)/60 ))
echo "  exit code=$RC  elapsed=${MIN}min"
grep -E "cells:|Mesh OK" log.snappyHexMesh | tail -5
if grep -q "FOAM FATAL" log.snappyHexMesh; then
    grep -A3 "FOAM FATAL" log.snappyHexMesh | head -10
    die "snappyHexMesh FOAM FATAL"
fi

# 6) reconstructParMesh
step "Step 6: reconstructParMesh"
reconstructParMesh -constant > log.reconstructParMesh 2>&1 \
    || die "reconstructParMesh failed"

# 7) writeCellCentres + foamToVTK (provide cell centre field for VTK enclose test)
step "Step 7: writeCellCentres + foamToVTK (cell-centre VTK)"
postProcess -func writeCellCentres -constant > log.writeCellCentres 2>&1 || true
foamToVTK -constant -fields '(C cellCentres)' > log.foamToVTK 2>&1 || \
  foamToVTK -constant > log.foamToVTK 2>&1 || true
# foamToVTK in v2312 writes to VTK/<casename>_0/ — list whatever .vtu it produced
find VTK -name '*.vtu' 2>/dev/null | head -5 || true

# 8) Build allCrowns cellSet (VTK enclose test) then convert to cellZone
step "Step 8a: classify cells inside crown STLs (VTK)"
/scratch/hongyuye/envs/sam3d-objects/bin/python3 build_allcrowns_from_stls.py 2>&1 | tee log.allCrownsClassify

step "Step 8b: topoSet (cellSet -> cellZone allCrowns)"
topoSet -dict system/topoSetDict.allCrownsRebuild > log.topoSet 2>&1 \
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
echo "  MESH DONE  (${SECONDS}s total)"
echo "========================================================"
