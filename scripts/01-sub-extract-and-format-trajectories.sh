#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --time=1:00:00
#SBATCH --mem=32G
#SBATCH --account=cbartel
#SBATCH --job-name=01-extract
#SBATCH --partition=msismall,msidmc

# Step 01: one JSON of clean-slab DFT trajectories per bulk composition (data/01_composition_jsons/).

SCRIPT_DIR="${SLURM_SUBMIT_DIR:-$(dirname "$(realpath "$0")")}"
LOG_DIR=$(realpath -m "$SCRIPT_DIR/../logs")

mkdir -p "$LOG_DIR"
exec > "$LOG_DIR/01_extract_${SLURM_JOB_ID}.o" 2> "$LOG_DIR/01_extract_${SLURM_JOB_ID}.e"

time python "$SCRIPT_DIR/01-extract-and-format-trajectories.py" --cores "$SLURM_CPUS_PER_TASK"
