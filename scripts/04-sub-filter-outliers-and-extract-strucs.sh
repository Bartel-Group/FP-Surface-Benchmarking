#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --time=1:00:00
#SBATCH --mem=500GB
#SBATCH --account=cbartel
#SBATCH --job-name=4-filter-strucs
#SBATCH --partition=msismall,msidmc,msibigmem

SCRIPT_DIR="${SLURM_SUBMIT_DIR:-$(dirname "$(realpath "$0")")}"
PARENT_DIR=$(realpath "$SCRIPT_DIR/..")
LOG_DIR=$(realpath "$PARENT_DIR/logs")

mkdir -p "$LOG_DIR"

exec > "$LOG_DIR/_4_log_filter_strucs_${SLURM_JOB_ID}.o" \
     2> "$LOG_DIR/_4_log_filter_strucs_${SLURM_JOB_ID}.e"

time python "$SCRIPT_DIR/4-filter-outliers-and-extract-strucs.py" \
    --fmax-thresh 0.05 \
    --z-thresh 5.0 \
    --local-thresh 0.05 \
    --cores $SLURM_CPUS_PER_TASK
