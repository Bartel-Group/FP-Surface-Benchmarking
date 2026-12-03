#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=0:15:00
#SBATCH --mem=50G
#SBATCH --account=cbartel
#SBATCH --job-name=09-plot-mace-omat-ivf
#SBATCH --partition=msidmc,msismall,msibigmem

# Step 09: MACE-OMat-0 from-initial vs from-final relaxed surface energies (figures/).

SCRIPT_DIR="${SLURM_SUBMIT_DIR:-$(dirname "$(realpath "$0")")}"
LOG_DIR=$(realpath -m "$SCRIPT_DIR/../logs")

mkdir -p "$LOG_DIR"
exec > "$LOG_DIR/09_plot_initial_vs_final_${SLURM_JOB_ID}.o" 2> "$LOG_DIR/09_plot_initial_vs_final_${SLURM_JOB_ID}.e"

time python "$SCRIPT_DIR/09-plot-mace-omat-initial-vs-final-surface-energies.py"
