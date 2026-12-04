#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --time=1:00:00
#SBATCH --mem=150G
#SBATCH --account=cbartel
#SBATCH --job-name=15-static-energy-residuals
#SBATCH --partition=msismall,msibigmem

# Step 15: per-atom slab and bulk energy residuals behind the MACE-OMat-0 static violin (data/08_csvs/).

SCRIPT_DIR="${SLURM_SUBMIT_DIR:-$(dirname "$(realpath "$0")")}"
LOG_DIR=$(realpath -m "$SCRIPT_DIR/../logs")

mkdir -p "$LOG_DIR"
exec > "$LOG_DIR/15_static_energy_residuals_${SLURM_JOB_ID}.o" 2> "$LOG_DIR/15_static_energy_residuals_${SLURM_JOB_ID}.e"

time python "$SCRIPT_DIR/15-extract-static-energy-residuals.py" --cores "$SLURM_CPUS_PER_TASK"
