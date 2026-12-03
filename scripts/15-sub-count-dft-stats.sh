#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=4:00:00
#SBATCH --mem=32G
#SBATCH --account=cbartel
#SBATCH --job-name=15-count-dft-stats
#SBATCH --partition=msismall,msidmc,msibigmem

SCRIPT_DIR="${SLURM_SUBMIT_DIR:-$(dirname "$(realpath "$0")")}" 
PARENT_DIR=$(realpath "$SCRIPT_DIR/..")
LOG_DIR=$(realpath "$PARENT_DIR/logs")

mkdir -p "$LOG_DIR"

exec > "$LOG_DIR/_15_log_count_dft_stats_${SLURM_JOB_ID}.o" \
     2> "$LOG_DIR/_15_log_count_dft_stats_${SLURM_JOB_ID}.e"

time python "$SCRIPT_DIR/15-count_dft_stats.py" \
     --composition-dir "$PARENT_DIR/data/1_composition_jsons_from_trajectories" \
     --merged-dir "$PARENT_DIR/data/3_merged_dft_jsons" \
     --filtered-dir "$PARENT_DIR/data/4_filtered_dft_jsons" \
     --out-dir "$PARENT_DIR/data/5_dft_stats" \
     --cores "$SLURM_CPUS_PER_TASK"