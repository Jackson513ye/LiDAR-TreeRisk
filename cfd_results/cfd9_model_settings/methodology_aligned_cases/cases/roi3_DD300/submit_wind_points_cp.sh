#!/bin/bash
#SBATCH --job-name=wpR3D300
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
if [ -n "${FOAM_BASH:-}" ]; then source "$FOAM_BASH"; fi

cd "/scratch/hongyuye/roi3/openfoam/case_rot_DD300"
echo "[$(date +%T)] sampling roi3 DD300 (371 points)"
postProcess -func sampleDict.windPoints -time 5000 > log.windPoints 2>&1
echo "[$(date +%T)] done"
find postProcessing -maxdepth 5 -type f -name '*windPoints*' -o -name '*wind_points*' | sort
