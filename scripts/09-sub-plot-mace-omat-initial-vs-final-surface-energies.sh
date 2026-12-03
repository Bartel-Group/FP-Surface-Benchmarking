#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=0:15:00
#SBATCH --mem=50G
#SBATCH --account=cbartel
#SBATCH --job-name=9-plot-mace-omat-ivf
#SBATCH --partition=msidmc,msismall,msibigmem

SCRIPT_DIR="${SLURM_SUBMIT_DIR:-$(dirname "$(realpath "$0")")}" 
PARENT_DIR=$(realpath "$SCRIPT_DIR/..")
LOG_DIR=$(realpath "$PARENT_DIR/logs")

mkdir -p "$LOG_DIR"

exec > "$LOG_DIR/_9_log_plot_mace_omat_initial_vs_final_${SLURM_JOB_ID}.o" \
     2> "$LOG_DIR/_9_log_plot_mace_omat_initial_vs_final_${SLURM_JOB_ID}.e"

time python "$SCRIPT_DIR/9-plot_mace_omat_initial_vs_final_surface_energies.py" \
     --output-dir "$PARENT_DIR/figures"