#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=0:15:00
#SBATCH --mem=36G
#SBATCH --account=cbartel
#SBATCH --job-name=1-sub-dft-last-frames
#SBATCH --partition=msismall
#SBATCH --output=../calcs/slurm-%j.out
#SBATCH --array=0-3

SCRIPT_DIR="${SLURM_SUBMIT_DIR:-$(dirname "$(realpath "$0")")}"
PARENT_DIR=$(realpath "$SCRIPT_DIR/..")
LOG_DIR="$PARENT_DIR/calcs"
mkdir -p "$LOG_DIR"
export PATH=/users/3/lanne056/.conda/envs/uma/bin:$PATH

exec > "$LOG_DIR/_1_log_dft_last_frames_${SLURM_JOB_ID}.o" 2> "$LOG_DIR/_1_log_dft_last_frames_${SLURM_JOB_ID}.e"

time python "$SCRIPT_DIR/1-dft-last-frames.py" --chunk "$SLURM_ARRAY_TASK_ID" --n-chunks 4 --workers 16
