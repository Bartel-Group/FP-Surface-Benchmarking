#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --time=1:00:00
#SBATCH --mem=500GB
#SBATCH --account=cbartel
#SBATCH --job-name=04-filter-strucs
#SBATCH --partition=msismall,msidmc,msibigmem

# Step 04: Method C filtering and export of FP input structures (thresholds: script defaults, as in the paper).

SCRIPT_DIR="${SLURM_SUBMIT_DIR:-$(dirname "$(realpath "$0")")}"
LOG_DIR=$(realpath -m "$SCRIPT_DIR/../logs")

mkdir -p "$LOG_DIR"
exec > "$LOG_DIR/04_filter_${SLURM_JOB_ID}.o" 2> "$LOG_DIR/04_filter_${SLURM_JOB_ID}.e"

time python "$SCRIPT_DIR/04-filter-outliers-and-extract-strucs.py" --cores "$SLURM_CPUS_PER_TASK"
