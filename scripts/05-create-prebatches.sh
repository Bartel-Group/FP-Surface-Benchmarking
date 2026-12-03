#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=72:00:00
#SBATCH --mem=499GB
#SBATCH --account=cbartel
#SBATCH --job-name=05-create-prebatches
#SBATCH --partition=msidmc

# Step 05: prebatch the step 04 structure files with the batch sizes step 06 uses.
# Usage: sbatch 05-create-prebatches.sh [--force] [--dry-run]

set -euo pipefail

SCRIPT_DIR="${SLURM_SUBMIT_DIR:-$(dirname "$(realpath "$0")")}"
REPO_DIR=$(realpath "$SCRIPT_DIR/..")
STRUCS_DIR="$REPO_DIR/data/04_strucs"
LOG_DIR="$REPO_DIR/logs"

mkdir -p "$LOG_DIR"
exec > "$LOG_DIR/05_create_prebatches_${SLURM_JOB_ID:-local}.o" 2> "$LOG_DIR/05_create_prebatches_${SLURM_JOB_ID:-local}.e"

# structure file : batch size (must match launch.batch_size in 06-run-fp-models.sh); all-slabs last
for entry in bulk_strucs:50 slab_strucs_initial:250 slab_strucs_final:250 slab_strucs_all:2500; do
    name=${entry%%:*}; size=${entry##*:}
    echo "== $name (batch size $size)"
    time python "$SCRIPT_DIR/05-prebatch-creator.py" --structure-file "$STRUCS_DIR/$name.json" --batch-sizes "$size" "$@"
done
