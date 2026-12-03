#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --time=0:15:00
#SBATCH --mem=64G
#SBATCH --account=cbartel
#SBATCH --job-name=3-merge-dft
#SBATCH --partition=msismall,msidmc

SCRIPT_DIR="${SLURM_SUBMIT_DIR:-$(dirname "$(realpath "$0")")}"
PARENT_DIR=$(realpath "$SCRIPT_DIR/..")
LOG_DIR=$(realpath "$PARENT_DIR/logs")

mkdir -p "$LOG_DIR"

exec > "$LOG_DIR/_3_log_merge_dft_${SLURM_JOB_ID}.o" \
     2> "$LOG_DIR/_3_log_merge_dft_${SLURM_JOB_ID}.e"

time python "$SCRIPT_DIR/3-merge-dft.py" \
    --cores $SLURM_CPUS_PER_TASK
