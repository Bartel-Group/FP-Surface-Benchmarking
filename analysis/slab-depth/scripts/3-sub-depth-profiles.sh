#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=0:10:00
#SBATCH --mem=4G
#SBATCH --account=cbartel
#SBATCH --job-name=3-sub-depth-profiles
#SBATCH --partition=msismall
#SBATCH --output=../calcs/slurm-%j.out

SCRIPT_DIR="${SLURM_SUBMIT_DIR:-$(dirname "$(realpath "$0")")}"
PARENT_DIR=$(realpath "$SCRIPT_DIR/..")
LOG_DIR="$PARENT_DIR/calcs"
mkdir -p "$LOG_DIR"
export PATH=/users/3/lanne056/.conda/envs/uma/bin:$PATH

exec > "$LOG_DIR/_3_log_depth_profiles_${SLURM_JOB_ID}.o" 2> "$LOG_DIR/_3_log_depth_profiles_${SLURM_JOB_ID}.e"

time python "$SCRIPT_DIR/3-depth-profiles.py" --workers 4
