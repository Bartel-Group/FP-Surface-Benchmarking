#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=0:10:00
#SBATCH --mem=50G
#SBATCH --account=cbartel
#SBATCH --job-name=13-plot-mu-o-pressure
#SBATCH --partition=msismall,msidmc

# Step 13: O2 pressure ratio at 1000 K implied by the mu_O residuals (figures/).

SCRIPT_DIR="${SLURM_SUBMIT_DIR:-$(dirname "$(realpath "$0")")}"
LOG_DIR=$(realpath -m "$SCRIPT_DIR/../logs")

mkdir -p "$LOG_DIR"
exec > "$LOG_DIR/13_plot_pressure_ratio_${SLURM_JOB_ID}.o" 2> "$LOG_DIR/13_plot_pressure_ratio_${SLURM_JOB_ID}.e"

time python "$SCRIPT_DIR/13-plot-intersection-mu-o-pressure-ratio.py" --temperature 1000 --subset-dft-range -10 0 --subset-dft-range -10 10
