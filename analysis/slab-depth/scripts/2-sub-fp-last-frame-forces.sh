#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=0:15:00
#SBATCH --mem=8G
#SBATCH --account=cbartel
#SBATCH --job-name=2-sub-fp-last-frame-forces
#SBATCH --partition=msismall
#SBATCH --output=../calcs/slurm-%j.out
#SBATCH --array=0-2

SCRIPT_DIR="${SLURM_SUBMIT_DIR:-$(dirname "$(realpath "$0")")}"
PARENT_DIR=$(realpath "$SCRIPT_DIR/..")
LOG_DIR="$PARENT_DIR/calcs"
mkdir -p "$LOG_DIR"
export PATH=/users/3/lanne056/.conda/envs/uma/bin:$PATH

exec > "$LOG_DIR/_2_log_fp_last_frame_forces_${SLURM_JOB_ID}.o" 2> "$LOG_DIR/_2_log_fp_last_frame_forces_${SLURM_JOB_ID}.e"

MODELS=(mace-mp0 mace-mpa mace-omat)
time python "$SCRIPT_DIR/2-fp-last-frame-forces.py" --model "${MODELS[$SLURM_ARRAY_TASK_ID]}"
