#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --time=1:00:00
#SBATCH --mem=32G
#SBATCH --account=cbartel
#SBATCH --job-name=1-extract
#SBATCH --partition=msismall,msidmc

SCRIPT_DIR="${SLURM_SUBMIT_DIR:-$(dirname "$(realpath "$0")")}"
PARENT_DIR=$(realpath "$SCRIPT_DIR/..")
LOG_DIR=$(realpath "$PARENT_DIR/logs")
METADATA_SRC=$(realpath "$PARENT_DIR/metadata/oc22_metadata.pkl")
SUMMARY_FILE=$(realpath -m "$PARENT_DIR/metadata/1-composition_summary.json")
TRAJ_DIR=$(realpath "/scratch.global/noord014/projects/ocp/oc22/cat_trajectories")

mkdir -p "$LOG_DIR"
exec > "$LOG_DIR/_1_log_extract_${SLURM_JOB_ID}.o" 2> "$LOG_DIR/_1_log_extract_${SLURM_JOB_ID}.e"

echo "Extracting and Formatting OC22 Trajectories..."
time python "$SCRIPT_DIR/1-extract-and-format-trajectories.py" \
    --metadata "$METADATA_SRC" \
    --traj-dir "$TRAJ_DIR" \
    --summary-file "$SUMMARY_FILE" \
    --cores $SLURM_CPUS_PER_TASK
