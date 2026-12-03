#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --time=1:00:00
#SBATCH --mem=150G
#SBATCH --account=cbartel
#SBATCH --job-name=extract-static-energy-residuals
#SBATCH --partition=msismall,msibigmem

SCRIPT_DIR="${SLURM_SUBMIT_DIR:-$(dirname "$(realpath "$0")")}"
PARENT_DIR=$(realpath "$SCRIPT_DIR/..")
LOG_DIR=$(realpath "$PARENT_DIR/logs")

mkdir -p "$LOG_DIR"

exec > "$LOG_DIR/_log_extract_static_energy_residuals_${SLURM_JOB_ID}.o" \
     2> "$LOG_DIR/_log_extract_static_energy_residuals_${SLURM_JOB_ID}.e"

time python "$SCRIPT_DIR/extract_static_energy_residuals.py" \
    --merged-dir "$PARENT_DIR/data/7_merged_fp_jsons" \
    --residuals-csv "$PARENT_DIR/data/8_csvs/per_model_residuals.csv" \
    --out-dir "$PARENT_DIR/data/8_csvs" \
    --cores "$SLURM_CPUS_PER_TASK"
