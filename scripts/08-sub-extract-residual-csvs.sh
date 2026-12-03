#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --time=0:30:00
#SBATCH --mem=250G
#SBATCH --account=cbartel
#SBATCH --job-name=8-extract-mace-omat-plot-data
#SBATCH --partition=msidmc,msismall,msibigmem

SCRIPT_DIR="${SLURM_SUBMIT_DIR:-$(dirname "$(realpath "$0")")}" 
PARENT_DIR=$(realpath "$SCRIPT_DIR/..")
LOG_DIR=$(realpath "$PARENT_DIR/logs")

mkdir -p "$LOG_DIR"

exec > "$LOG_DIR/_8_log_extract_mace_omat_plot_data_${SLURM_JOB_ID}.o" \
     2> "$LOG_DIR/_8_log_extract_mace_omat_plot_data_${SLURM_JOB_ID}.e"

time python "$SCRIPT_DIR/8-extract_mace_omat_plot_data.py" \
    --merged-dir "$PARENT_DIR/data/7_merged_fp_jsons" \
    --out-dir "$PARENT_DIR/data/8_csvs" \
    --models mace-omat mace-mpa mace-mp0 \
    --cores "$SLURM_CPUS_PER_TASK"