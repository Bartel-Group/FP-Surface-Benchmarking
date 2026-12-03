#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=0:10:00
#SBATCH --mem=50G
#SBATCH --account=cbartel
#SBATCH --job-name=14-plot-mu-o-tempdiff
#SBATCH --partition=msismall,msidmc

# Step 14: temperature difference at 1 atm implied by the mu_O residuals (figures/).

SCRIPT_DIR="${SLURM_SUBMIT_DIR:-$(dirname "$(realpath "$0")")}"
LOG_DIR=$(realpath -m "$SCRIPT_DIR/../logs")

mkdir -p "$LOG_DIR"
exec > "$LOG_DIR/14_plot_temperature_difference_${SLURM_JOB_ID}.o" 2> "$LOG_DIR/14_plot_temperature_difference_${SLURM_JOB_ID}.e"

time python "$SCRIPT_DIR/14-plot-intersection-mu-o-temperature-difference.py" --pressure 1.0 --subset-dft-range -10 0 --subset-dft-range -10 10
