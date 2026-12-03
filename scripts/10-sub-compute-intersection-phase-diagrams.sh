#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --time=0:15:00
#SBATCH --mem=100G
#SBATCH --account=cbartel
#SBATCH --job-name=10-intersections
#SBATCH --partition=msismall,msidmc,msibigmem

SCRIPT_DIR="${SLURM_SUBMIT_DIR:-$(dirname "$(realpath "$0")")}" 
PARENT_DIR=$(realpath "$SCRIPT_DIR/..")
LOG_DIR=$(realpath "$PARENT_DIR/logs")

mkdir -p "$LOG_DIR"

exec > "$LOG_DIR/_10_log_compute_intersection_phase_diagrams_${SLURM_JOB_ID}.o" \
     2> "$LOG_DIR/_10_log_compute_intersection_phase_diagrams_${SLURM_JOB_ID}.e"

time python "$SCRIPT_DIR/10-compute-intersection-phase-diagrams.py" \
    --output-dir "$PARENT_DIR/data/10_intersection_phase_diagrams" \
    --models mace-omat mace-mpa mace-mp0 \
    --cores "$SLURM_CPUS_PER_TASK"
