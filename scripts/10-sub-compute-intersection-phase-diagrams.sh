#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --time=0:15:00
#SBATCH --mem=100G
#SBATCH --account=cbartel
#SBATCH --job-name=10-intersections
#SBATCH --partition=msismall,msidmc,msibigmem

# Step 10: slab-pair O chemical potential intersections (data/10_intersection_phase_diagrams/).

SCRIPT_DIR="${SLURM_SUBMIT_DIR:-$(dirname "$(realpath "$0")")}"
LOG_DIR=$(realpath -m "$SCRIPT_DIR/../logs")

mkdir -p "$LOG_DIR"
exec > "$LOG_DIR/10_intersections_${SLURM_JOB_ID}.o" 2> "$LOG_DIR/10_intersections_${SLURM_JOB_ID}.e"

time python "$SCRIPT_DIR/10-compute-intersection-phase-diagrams.py" --models mace-omat mace-mpa mace-mp0 --cores "$SLURM_CPUS_PER_TASK"
