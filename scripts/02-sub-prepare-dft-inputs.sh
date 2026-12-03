#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=1:00:00
#SBATCH --mem=32G
#SBATCH --account=cbartel
#SBATCH --job-name=2-prep-inputs
#SBATCH --partition=msismall,msidmc

SCRIPT_DIR="${SLURM_SUBMIT_DIR:-$(dirname "$(realpath "$0")")}"
PARENT_DIR=$(realpath "$SCRIPT_DIR/..")
LOG_DIR=$(realpath "$PARENT_DIR/logs")

mkdir -p "$LOG_DIR"

exec > "$LOG_DIR/_2_log_prep_inputs_${SLURM_JOB_ID}.o" \
     2> "$LOG_DIR/_2_log_prep_inputs_${SLURM_JOB_ID}.e"

time python "$SCRIPT_DIR/2-prepare-DFT-inputs.py" \
    --cores $SLURM_CPUS_PER_TASK \
    --chunk-size 16