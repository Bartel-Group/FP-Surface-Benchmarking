#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --time=1:30:00
#SBATCH --mem=300G
#SBATCH --account=cbartel
#SBATCH --job-name=7-merge-fp
#SBATCH --partition=msidmc,msismall,msibigmem

SCRIPT_DIR="${SLURM_SUBMIT_DIR:-$(dirname "$(realpath "$0")")}"
PARENT_DIR=$(realpath "$SCRIPT_DIR/..")
LOG_DIR=$(realpath "$PARENT_DIR/logs")

mkdir -p "$LOG_DIR"

exec > "$LOG_DIR/_7_log_merge_fp_${SLURM_JOB_ID}.o" \
     2> "$LOG_DIR/_7_log_merge_fp_${SLURM_JOB_ID}.e"

time python "$SCRIPT_DIR/7-merge-fp-results.py" \
    --fp-models mace-omat mace-mpa mace-mp0 \
    --fp-evals-dir "$PARENT_DIR/FP-evaluations" \
    --relaxed-init-override initial-step-slabs-rerun \
    --cores "$SLURM_CPUS_PER_TASK"
