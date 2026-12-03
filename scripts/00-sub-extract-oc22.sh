#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=4:00:00
#SBATCH --mem=16G
#SBATCH --account=cbartel
#SBATCH --job-name=00-extract-oc22
#SBATCH --partition=msismall,msidmc

# Step 00: unpack the OC22 trajectory tarball into data/raw/.
# Expects data/raw/oc22_all-trajectories.tar.gz (see README). Run from scripts/: sbatch 00-sub-extract-oc22.sh

SCRIPT_DIR="${SLURM_SUBMIT_DIR:-$(dirname "$(realpath "$0")")}"
REPO_DIR=$(realpath "$SCRIPT_DIR/..")
RAW_DIR="$REPO_DIR/data/raw"
LOG_DIR="$REPO_DIR/logs"

mkdir -p "$LOG_DIR"
exec > "$LOG_DIR/00_extract_oc22_${SLURM_JOB_ID}.o" 2> "$LOG_DIR/00_extract_oc22_${SLURM_JOB_ID}.e"

time tar xzf "$RAW_DIR/oc22_all-trajectories.tar.gz" -C "$RAW_DIR"
