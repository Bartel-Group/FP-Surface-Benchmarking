#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=72:00:00
#SBATCH --mem=499GB
#SBATCH --account=cbartel
#SBATCH --job-name=5-create-prebatches
#SBATCH --partition=msidmc

set -euo pipefail

# Create prebatches for structure files/sizes defined in the universal submission script
# Usage: sbatch [--force] [--dry-run] scripts/5-create_prebatches_from_launcher_defaults.sh
# Or run locally: ./scripts/5-create_prebatches_from_launcher_defaults.sh [--force] [--dry-run] [--prebatch-root PATH]

SCRIPT_DIR="${SLURM_SUBMIT_DIR:-$(dirname "$(realpath "$0")")}"
REPO_ROOT=$(realpath "$SCRIPT_DIR/..")
LOG_DIR="$REPO_ROOT/logs"
PREBATCH_CREATOR="$SCRIPT_DIR/5-prebatch_creator.py"

mkdir -p "$LOG_DIR"

exec > "$LOG_DIR/_5_log_create_prebatches_${SLURM_JOB_ID}.o" \
     2> "$LOG_DIR/_5_log_create_prebatches_${SLURM_JOB_ID}.e"

FORCE=false
DRY_RUN=false
PREBATCH_ROOT=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --force)
      FORCE=true; shift;;
    --dry-run)
      DRY_RUN=true; shift;;
    --prebatch-root)
      PREBATCH_ROOT="$2"; shift 2;;
    *) echo "Unknown arg: $1"; exit 2;;
  esac
done

if [ ! -f "$PREBATCH_CREATOR" ]; then
  echo "Error: prebatch creator not found: $PREBATCH_CREATOR" >&2
  exit 2
fi

echo "========================================================="
echo "Creating prebatches for launcher defaults"
echo "========================================================="
echo "Started at: $(date)"
echo "Prebatch creator: $PREBATCH_CREATOR"
if [ "$FORCE" = true ]; then
  echo "Mode: FORCE (recreate existing prebatches)"
fi
if [ "$DRY_RUN" = true ]; then
  echo "Mode: DRY RUN (no files will be created)"
fi
if [ -n "$PREBATCH_ROOT" ]; then
  echo "Custom prebatch root: $PREBATCH_ROOT"
fi
echo "========================================================="
echo ""

STRUCS_DIR=$(realpath "$SCRIPT_DIR/../data/4_strucs")

time {

# Mapping of structure files -> default batch sizes (from 6-universal-model-submission.sh)
declare -A FILE_TO_SIZES
FILE_TO_SIZES["$STRUCS_DIR/4_bulk_strucs.json"]=50
FILE_TO_SIZES["$STRUCS_DIR/4_slab_strucs_initial.json"]=250
FILE_TO_SIZES["$STRUCS_DIR/4_slab_strucs_final.json"]=250
FILE_TO_SIZES["$STRUCS_DIR/4_slab_strucs_all.json"]=2500

echo "Creating prebatches for launcher defaults..."
# Iterate in a deterministic order so 'all-slabs' runs last
ORDERED_FILES=(
  "$STRUCS_DIR/4_bulk_strucs.json"
  "$STRUCS_DIR/4_slab_strucs_initial.json"
  "$STRUCS_DIR/4_slab_strucs_final.json"
  "$STRUCS_DIR/4_slab_strucs_all.json"
)

for sf in "${ORDERED_FILES[@]}"; do
  # Skip any file not present in the sizes mapping
  if [ -z "${FILE_TO_SIZES[$sf]+x}" ]; then
    echo "Warning: no batch size configured for $sf; skipping"
    continue
  fi
  size=${FILE_TO_SIZES[$sf]}
  echo "\n-> Structure file: $sf  batch_size: $size"

  cmd=(python3 "$PREBATCH_CREATOR" --structure-file "$sf" --batch-sizes "$size")
  if [ -n "$PREBATCH_ROOT" ]; then
    cmd+=(--prebatch-root "$PREBATCH_ROOT")
  fi
  if [ "$FORCE" = true ]; then
    cmd+=(--force)
  fi
  if [ "$DRY_RUN" = true ]; then
    cmd+=(--dry-run)
  fi

  echo "Running: ${cmd[*]}"
  "${cmd[@]}"
done

echo ""
echo "All requested prebatches processed."

} # end time block

echo ""
echo "========================================================="
echo "Completed at: $(date)"
echo "========================================================="
