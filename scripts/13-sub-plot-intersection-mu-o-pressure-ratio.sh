#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=0:10:00
#SBATCH --mem=50G
#SBATCH --account=cbartel
#SBATCH --job-name=13-plot-mu-o-pressure
#SBATCH --partition=msismall,msidmc

SCRIPT_DIR="${SLURM_SUBMIT_DIR:-$(dirname "$(realpath "$0")")}" 
PARENT_DIR=$(realpath "$SCRIPT_DIR/..")
LOG_DIR=$(realpath "$PARENT_DIR/logs")

mkdir -p "$LOG_DIR"

exec > "$LOG_DIR/_13_log_plot_intersection_mu_o_pressure_ratio_${SLURM_JOB_ID}.o" \
     2> "$LOG_DIR/_13_log_plot_intersection_mu_o_pressure_ratio_${SLURM_JOB_ID}.e"

time python "$SCRIPT_DIR/13-plot_intersection_mu_o_pressure_ratio.py" \
    --csv-path "$PARENT_DIR/data/11_csvs/intersection_mu_o_residuals.csv" \
    --output-dir "$PARENT_DIR/figures" \
    --temperature 1000 \
    "$@"