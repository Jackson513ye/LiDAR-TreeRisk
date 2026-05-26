#!/bin/bash
#SBATCH --job-name=solveR3D220
#SBATCH --partition=compute-p1
#SBATCH --nodes=1
#SBATCH --ntasks=48
#SBATCH --cpus-per-task=1
#SBATCH --time=08:00:00
#SBATCH --mem-per-cpu=3800M
#SBATCH --output=slurm-solvecp-%j.out
#SBATCH --error=slurm-solvecp-%j.err
# ────────────────────────────────────────────────────────────────────────────
# simpleFoam on compute-p1 partition (48 cores, 8h max).
# Uses system/decomposeParDict.cp (48 subdomains).
# If endTime is not reached in 8h, resubmit this same script (it auto-resumes
# via startFrom latestTime, which we set on the fly).
# ────────────────────────────────────────────────────────────────────────────
set -eo pipefail
module load 2025 openmpi/4.1.7 openfoam/2312
source ${FOAM_BASH:-/dev/null} 2>/dev/null || true
cd $SLURM_SUBMIT_DIR

echo "========================================================"
echo "  Solver job $SLURM_JOB_ID  (compute-p1, 48 cores)"
echo "  $(date)"; echo "  Node: $(hostname)"
echo "========================================================"

# Sanity: mesh must exist
[ -d constant/polyMesh ] || { echo "FATAL: no constant/polyMesh"; exit 1; }

# If 0/ has stale fields with old mesh size, restore from 0.orig if present
if [ -d 0.orig ] && [ ! -f 0/cellLevel ]; then
    : # 0/ is the user's IC dir; do not touch
fi

# Decide start time: prefer reconstructed case/<N>/, else processor0/<N>/, else 0
LATEST=$({ ls -d [0-9]*/ 2>/dev/null || true; } | sed 's:/$::' | grep -E '^[0-9]+(\.[0-9]+)?$' | sort -n | tail -1 || true)
LATEST_PROC=$({ ls -d processor0/[0-9]* 2>/dev/null || true; } | xargs -r -n1 basename 2>/dev/null \
    | grep -E '^[0-9]+$' | sort -n | tail -1 || true)

if [ -n "$LATEST" ] && [ "$LATEST" != "0" ]; then
    echo "  Resuming from reconstructed latestTime=$LATEST"
    sed -i 's/^startFrom .*/startFrom       latestTime;/' system/controlDict
    echo "[$(date +%T)] decomposePar (compute-p1, 48 subdomains)..."
    decomposePar -force -decomposeParDict system/decomposeParDict.cp \
        > log.decomposePar_solve 2>&1
elif [ -n "$LATEST_PROC" ] && [ "$LATEST_PROC" != "0" ]; then
    echo "  Resuming from processor checkpoint at time $LATEST_PROC (skip decomposePar)"
    sed -i 's/^startFrom .*/startFrom       latestTime;/' system/controlDict
else
    echo "  Starting from time 0"
    sed -i 's/^startFrom .*/startFrom       startTime;/' system/controlDict
    echo "[$(date +%T)] decomposePar (compute-p1, 48 subdomains)..."
    decomposePar -force -decomposeParDict system/decomposeParDict.cp \
        > log.decomposePar_solve 2>&1
fi

echo "[$(date +%T)] simpleFoam on $SLURM_NTASKS cores..."
mpirun -np $SLURM_NTASKS simpleFoam -parallel \
       -decomposeParDict system/decomposeParDict.cp \
       > log.simpleFoam 2>&1
RC=$?
echo "  simpleFoam exit code: $RC"
tail -20 log.simpleFoam | grep -E "Time =|ExecutionTime" | tail -10 || true

echo "[$(date +%T)] reconstructPar -latestTime..."
reconstructPar -latestTime > log.reconstructPar 2>&1 || true

# Cleanup decomposed dirs to save space (latestTime already reconstructed)
rm -rf processor*

echo "=== Solver job complete at $(date), wall=${SECONDS}s ==="
echo "Convergence (last 20):"
grep -E "Solving for Ux|Solving for Uy|Solving for p" log.simpleFoam | tail -20
