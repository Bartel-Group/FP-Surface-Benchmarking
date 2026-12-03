#!/bin/bash
# Step 06: run a foundation potential (FP) on the step 04 structures with forward-pass-workflow.
#
# Usage: ./06-run-fp-models.sh <model> <workflow> <data> [mode]
#   model:    mace-mp0 | mace-mpa | mace-omat
#   workflow: prediction (single point on the DFT geometry) | relaxation
#   data:     bulk | all-slabs | initial-step-slabs | final-step-slabs
#   mode:     setup-only | full-run (default) | check-status | collect-only | resubmit-failed
#
# Runs used in the paper (each model, then collect-only once the jobs finish):
#   prediction  all-slabs            every DFT frame kept by step 04 (static surface energies)
#   prediction  bulk                 DFT-relaxed bulks
#   relaxation  bulk                 cell relaxed
#   relaxation  initial-step-slabs   from the first kept DFT frame, fixed cell
#   relaxation  final-step-slabs     from the final DFT frame, fixed cell
#
# Settings come from 06-baseline-fp-configs.json; the model- and data-specific settings below take precedence.
# Results go to data/fp-evaluations/<model>/<workflow>/<data>/, reusing prebatches from step 05.

set -euo pipefail

if [ $# -lt 3 ]; then
    sed -n '3,8p' "$0"; exit 2
fi
MODEL=$1; WORKFLOW=$2; DATA=$3; MODE=${4:-full-run}

SCRIPT_DIR=$(dirname "$(realpath "$0")")
REPO_DIR=$(realpath "$SCRIPT_DIR/..")
STRUCS_DIR="$REPO_DIR/data/04_strucs"
EVAL_DIR="$REPO_DIR/data/fp-evaluations"
BASELINE_CONFIG="$SCRIPT_DIR/06-baseline-fp-configs.json"

case "$MODEL" in
    mace-mp0)  OVERRIDES=("mace.models=medium") ;;
    mace-mpa)  OVERRIDES=("mace.models=mediummpa0") ;;
    mace-omat) OVERRIDES=("mace.models=mediumomat0") ;;
    *) echo "Unknown model: $MODEL" >&2; exit 2 ;;
esac

case "$WORKFLOW" in
    prediction|relaxation) WORKFLOW_SCRIPT="$REPO_DIR/forward-pass-workflow/${WORKFLOW}_workflow.py" ;;
    *) echo "Unknown workflow: $WORKFLOW" >&2; exit 2 ;;
esac

case "$DATA" in
    bulk)
        STRUCTURE_FILE="$STRUCS_DIR/bulk_strucs.json"
        OVERRIDES+=("launch.batch_size=50" "slurm.cpus_per_task=8" "slurm.walltime_in_hours=4" "mace.relax_cell=True") ;;
    initial-step-slabs)
        STRUCTURE_FILE="$STRUCS_DIR/slab_strucs_initial.json"
        OVERRIDES+=("launch.batch_size=250" "slurm.cpus_per_task=32" "slurm.walltime_in_hours=12" "mace.relax_cell=False") ;;
    final-step-slabs)
        STRUCTURE_FILE="$STRUCS_DIR/slab_strucs_final.json"
        OVERRIDES+=("launch.batch_size=250" "slurm.cpus_per_task=32" "slurm.walltime_in_hours=12" "mace.relax_cell=False") ;;
    all-slabs)
        STRUCTURE_FILE="$STRUCS_DIR/slab_strucs_all.json"
        OVERRIDES+=("launch.batch_size=2500" "slurm.cpus_per_task=8" "slurm.walltime_in_hours=8" "mace.relax_cell=False") ;;
    *) echo "Unknown data: $DATA" >&2; exit 2 ;;
esac
OVERRIDES+=("launch.save_interval=5")

# Add the baseline settings that are not set above (nested sections flattened to section.key=value)
PROTECTED=$(printf '%s\n' "${OVERRIDES[@]}" | cut -d= -f1)
BASELINE=$(PROTECTED="$PROTECTED" python3 - "$BASELINE_CONFIG" <<'EOF'
import json, os, sys
protected = set(os.environ["PROTECTED"].split())
model_sections = {"relaxation_configs", "relaxer_configs", "predict_structure_configs"}

def flatten(d, parent=""):
    for k, v in d.items():
        if k.startswith("_"):
            continue
        key = parent if k in model_sections else (f"{parent}.{k}" if parent else k)
        if isinstance(v, dict):
            yield from flatten(v, key)
        else:
            yield key, v

for key, value in flatten(json.load(open(sys.argv[1]))):
    if key not in protected:
        print(f"{key}={value}")
EOF
)
while IFS= read -r line; do
    [ -n "$line" ] && OVERRIDES+=("$line")
done <<< "$BASELINE"

[ -f "$STRUCTURE_FILE" ] || { echo "Structure file not found: $STRUCTURE_FILE (run step 04)" >&2; exit 1; }

CMD=(python "$WORKFLOW_SCRIPT" "$STRUCTURE_FILE" mace
     --parent-reference-dir "$EVAL_DIR/$MODEL/$WORKFLOW/$DATA/scripts")
case "$MODE" in
    setup-only)      CMD+=(--use-prebatched --config-override "${OVERRIDES[@]}") ;;
    full-run)        CMD+=(--submit-jobs --use-prebatched --config-override "${OVERRIDES[@]}") ;;
    resubmit-failed) CMD+=(--resubmit-failed --use-prebatched --config-override "${OVERRIDES[@]}") ;;
    check-status)    CMD+=(--check-status) ;;
    collect-only)    CMD+=(--collect-only) ;;
    *) echo "Unknown mode: $MODE" >&2; exit 2 ;;
esac

echo "$MODEL $WORKFLOW $DATA ($MODE)"
printf '  %s\n' "${OVERRIDES[@]}"
"${CMD[@]}"
