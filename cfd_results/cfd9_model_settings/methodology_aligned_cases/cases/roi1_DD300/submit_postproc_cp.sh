#!/bin/bash
#SBATCH --job-name=postR1D300
#SBATCH --partition=compute-p1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=3000M
#SBATCH --time=00:30:00
#SBATCH --output=slurm-postproc-%j.out
#SBATCH --error=slurm-postproc-%j.err

set -e
CASE=/scratch/hongyuye/roi1/openfoam/case_rot_DD300
PYTHON=/scratch/hongyuye/envs/sam3d-objects/bin/python3

cd "$CASE"
module purge
module load 2025 openmpi/4.1.7 openfoam/2312
source "$FOAM_BASH" 2>/dev/null || true

echo "[$(date +%T)] postProcess -func sampleDict -time 5000 ..."
postProcess -func sampleDict -time 5000 > log.postProcess_sampleDict 2>&1
echo "[$(date +%T)] sampleDict done."
ls postProcessing/sampleDict/5000/

echo "[$(date +%T)] plotting ..."
export CASE_DIR="$CASE"
export SAMPLE_TIME=5000
export ROI_NAME=roi1_DD300
export BUILDING_STL_NAME=buildings_roi1.stl
export PED_Z=4.4
export REF_Z=12.9
export DTM_Z_MAX=2.89
"$PYTHON" "$CASE/plot_pedestrian_rot.py"
echo "[$(date +%T)] plot done."

ls -lh $CASE/figures/rot_*.png
