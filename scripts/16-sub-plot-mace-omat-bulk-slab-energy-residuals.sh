#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=0:15:00
#SBATCH --mem=50G
#SBATCH --account=cbartel
#SBATCH --job-name=16-plot-bulk-slab
#SBATCH --partition=msidmc,msismall,msibigmem

# Step 16: MACE-OMat-0 per-atom bulk and slab energy residual histograms (figures/).

SCRIPT_DIR="${SLURM_SUBMIT_DIR:-$(dirname "$(realpath "$0")")}"
LOG_DIR=$(realpath -m "$SCRIPT_DIR/../logs")

mkdir -p "$LOG_DIR"
exec > "$LOG_DIR/16_plot_bulk_slab_residuals_${SLURM_JOB_ID}.o" 2> "$LOG_DIR/16_plot_bulk_slab_residuals_${SLURM_JOB_ID}.e"

time python "$SCRIPT_DIR/16-plot-mace-omat-bulk-slab-energy-residuals.py"
