#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --time=0:30:00
#SBATCH --mem=250G
#SBATCH --account=cbartel
#SBATCH --job-name=08-extract-residual-csvs
#SBATCH --partition=msidmc,msismall,msibigmem

# Step 08: surface-energy residual CSVs (data/08_csvs/).

SCRIPT_DIR="${SLURM_SUBMIT_DIR:-$(dirname "$(realpath "$0")")}"
LOG_DIR=$(realpath -m "$SCRIPT_DIR/../logs")

mkdir -p "$LOG_DIR"
exec > "$LOG_DIR/08_extract_residual_csvs_${SLURM_JOB_ID}.o" 2> "$LOG_DIR/08_extract_residual_csvs_${SLURM_JOB_ID}.e"

time python "$SCRIPT_DIR/08-extract-residual-csvs.py" --models mace-omat mace-mpa mace-mp0 --cores "$SLURM_CPUS_PER_TASK"
