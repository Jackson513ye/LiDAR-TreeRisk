#!/bin/bash
#SBATCH --job-name=postSnap__ROI__
#SBATCH --partition=visual
#SBATCH --nodes=1
#SBATCH --cpus-per-task=1
#SBATCH --time=02:00:00
#SBATCH --mem-per-cpu=5500M
#SBATCH --ntasks=16
#SBATCH --output=slurm-postsnap-%j.out
#SBATCH --error=slurm-postsnap-%j.err
# ---------------------------------------------------------------------------
# Resume mesh pipeline AFTER snappy + reconstructParMesh have completed.
# Steps:
#   - writeCellCentres + foamToVTK (rerun, idempotent)
#   - build_allcrowns_from_stls.py (VTK enclose test -> cellSet)
#   - topoSet -dict topoSetDict.allCrownsRebuild (cellSet -> cellZone allCrowns)
#   - checkMesh
#   - rm -rf processor*
# ---------------------------------------------------------------------------
set -eo pipefail
module load 2025 openmpi/4.1.7 openfoam/2312
source ${FOAM_BASH:-/dev/null} 2>/dev/null || true
cd $SLURM_SUBMIT_DIR

step() { echo ""; echo "[$(date '+%T')] === $1 ==="; }
die()  { echo "FATAL: $1"; exit 1; }

echo "==================================================="
echo "  Post-snappy job $SLURM_JOB_ID  (roi__ROI__)"
echo "  $(date)"; echo "  Node: $(hostname)"
echo "==================================================="

# 0) Pre-flight: polyMesh must already be reconstructed
[ -d constant/polyMesh ] && [ -f constant/polyMesh/faces ] \
    || die "constant/polyMesh missing — snappy/reconstructParMesh hasn't run"
echo "  polyMesh/faces : $(stat -c %s constant/polyMesh/faces) bytes"
echo "  polyMesh/owner : $(stat -c %s constant/polyMesh/owner) bytes"

# 1) writeCellCentres + foamToVTK (idempotent — rewrite if missing)
step "Step 1: writeCellCentres + foamToVTK (cell-centre VTK)"
rm -rf VTK
postProcess -func writeCellCentres -constant > log.writeCellCentres 2>&1 || true
foamToVTK -constant -fields '(C cellCentres)' > log.foamToVTK 2>&1 || \
  foamToVTK -constant > log.foamToVTK 2>&1 || true
VTU=$(find VTK -name '*.vtu' 2>/dev/null | head -1 || true)
[ -n "$VTU" ] || die "no VTK .vtu produced"
echo "  using VTK file: $VTU"

# 2) build_allcrowns_from_stls.py (writes constant/polyMesh/sets/allCrownsSet)
step "Step 2: classify cells inside crown STLs (VTK enclose test)"
/scratch/hongyuye/envs/sam3d-objects/bin/python3 build_allcrowns_from_stls.py \
    2>&1 | tee log.allCrownsClassify
[ -f constant/polyMesh/sets/allCrownsSet ] || die "allCrownsSet not written"
N_INSIDE=$(awk 'NR>15 && /^[0-9]+$/{print; exit}' constant/polyMesh/sets/allCrownsSet || echo 0)
echo "  allCrowns inside cells: $N_INSIDE (preview)"

# 3) topoSet (cellSet -> cellZone allCrowns)
step "Step 3: topoSet (allCrownsSet -> cellZone allCrowns)"
topoSet -dict system/topoSetDict.allCrownsRebuild > log.topoSet 2>&1 \
    || echo "  WARNING: topoSet returned non-zero"
grep -E "Applying source setToCellZone|cellZone allCrowns|cellZones" log.topoSet | tail -10 || true

# 4) checkMesh
step "Step 4: checkMesh"
checkMesh -allGeometry -allTopology > log.checkMesh 2>&1 || true
grep -E "cells:|points:|faces:|Mesh OK|Failed|illegal" log.checkMesh | head -15

# 5) cleanup processor dirs (solver decomposes later)
step "Step 5: cleanup processor*"
rm -rf processor*

echo ""
echo "==================================================="
echo "  POST-SNAPPY DONE  (${SECONDS}s total)"
echo "==================================================="
