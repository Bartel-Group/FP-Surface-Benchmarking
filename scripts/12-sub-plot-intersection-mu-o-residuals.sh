#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=0:10:00
#SBATCH --mem=50G
#SBATCH --account=cbartel
#SBATCH --job-name=12-plot-mu-o
#SBATCH --partition=msismall,msidmc

# Step 12: mu_O^crit residual violins and slope-bucket histograms (figures/).

SCRIPT_DIR="${SLURM_SUBMIT_DIR:-$(dirname "$(realpath "$0")")}"
LOG_DIR=$(realpath -m "$SCRIPT_DIR/../logs")

mkdir -p "$LOG_DIR"
exec > "$LOG_DIR/12_plot_mu_o_residuals_${SLURM_JOB_ID}.o" 2> "$LOG_DIR/12_plot_mu_o_residuals_${SLURM_JOB_ID}.e"

time python "$SCRIPT_DIR/12-plot-intersection-mu-o-residuals.py"
