#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --time=1:30:00
#SBATCH --mem=300G
#SBATCH --account=cbartel
#SBATCH --job-name=07-merge-fp
#SBATCH --partition=msidmc,msismall,msibigmem

# Step 07: merge the FP results of all three models into the filtered DFT JSONs.

SCRIPT_DIR="${SLURM_SUBMIT_DIR:-$(dirname "$(realpath "$0")")}"
LOG_DIR=$(realpath -m "$SCRIPT_DIR/../logs")

mkdir -p "$LOG_DIR"
exec > "$LOG_DIR/07_merge_fp_${SLURM_JOB_ID}.o" 2> "$LOG_DIR/07_merge_fp_${SLURM_JOB_ID}.e"

time python "$SCRIPT_DIR/07-merge-fp-results.py" --fp-models mace-omat mace-mpa mace-mp0 --cores "$SLURM_CPUS_PER_TASK"
