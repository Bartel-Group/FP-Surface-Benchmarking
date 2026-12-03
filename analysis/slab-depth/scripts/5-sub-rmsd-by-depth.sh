#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=1:00:00
#SBATCH --mem=96G
#SBATCH --account=cbartel
#SBATCH --job-name=5-sub-rmsd-by-depth
#SBATCH --partition=msismall
#SBATCH --output=../calcs/slurm-%j.out

SCRIPT_DIR="${SLURM_SUBMIT_DIR:-$(dirname "$(realpath "$0")")}"
PARENT_DIR=$(realpath "$SCRIPT_DIR/..")
LOG_DIR="$PARENT_DIR/calcs"
mkdir -p "$LOG_DIR"
export PATH=/users/3/lanne056/.conda/envs/uma/bin:$PATH

exec > "$LOG_DIR/_5_log_rmsd_by_depth_${SLURM_JOB_ID}.o" 2> "$LOG_DIR/_5_log_rmsd_by_depth_${SLURM_JOB_ID}.e"

time python "$SCRIPT_DIR/5-rmsd-by-depth.py" --workers 16
