#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --time=0:15:00
#SBATCH --mem=100G
#SBATCH --account=cbartel
#SBATCH --job-name=11-extract-mu-o
#SBATCH --partition=msismall,msidmc

# Step 11: intersection mu_O residual CSV (data/11_csvs/).

SCRIPT_DIR="${SLURM_SUBMIT_DIR:-$(dirname "$(realpath "$0")")}"
LOG_DIR=$(realpath -m "$SCRIPT_DIR/../logs")

mkdir -p "$LOG_DIR"
exec > "$LOG_DIR/11_extract_mu_o_${SLURM_JOB_ID}.o" 2> "$LOG_DIR/11_extract_mu_o_${SLURM_JOB_ID}.e"

time python "$SCRIPT_DIR/11-extract-intersection-mu-o.py" --models mace-omat mace-mpa mace-mp0 --cores "$SLURM_CPUS_PER_TASK"
