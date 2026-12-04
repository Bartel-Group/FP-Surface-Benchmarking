#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=4:00:00
#SBATCH --mem=32G
#SBATCH --account=cbartel
#SBATCH --job-name=14-count-dft-stats
#SBATCH --partition=msismall,msidmc,msibigmem

# Step 14: DFT dataset counts after steps 01, 03 and 04 (data/14_dft_stats/).

SCRIPT_DIR="${SLURM_SUBMIT_DIR:-$(dirname "$(realpath "$0")")}"
LOG_DIR=$(realpath -m "$SCRIPT_DIR/../logs")

mkdir -p "$LOG_DIR"
exec > "$LOG_DIR/14_count_dft_stats_${SLURM_JOB_ID}.o" 2> "$LOG_DIR/14_count_dft_stats_${SLURM_JOB_ID}.e"

time python "$SCRIPT_DIR/14-count-dft-stats.py" --cores "$SLURM_CPUS_PER_TASK"
