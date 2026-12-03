#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=4:00:00
#SBATCH --mem=16G
#SBATCH --account=cbartel
#SBATCH --job-name=extract-oc22
#SBATCH --partition=msismall,msidmc

# SLURM copies the script to a spool directory ($0 becomes /var/spool/slurmd/...).
# $SLURM_SUBMIT_DIR is the directory from which you ran the sbatch command.
SCRIPT_DIR="${SLURM_SUBMIT_DIR:-$(dirname "$(realpath "$0")")}"
LOG_DIR=$(realpath "$SCRIPT_DIR/../logs")
DATA_DIR=$(realpath "$SCRIPT_DIR/../data")

# Ensure the logs directory exists
mkdir -p "$LOG_DIR"

# Redirect all subsequent stdout and stderr to the log files
exec > "$LOG_DIR/_log_extract_oc22_${SLURM_JOB_ID}.o" 2> "$LOG_DIR/_log_extract_oc22_${SLURM_JOB_ID}.e"

tar_start=$SECONDS
tar xvf "$DATA_DIR/oc22_all-trajectories.tar.gz" -C /scratch.global/noord014/projects/ocp/oc22
tar_duration=$((SECONDS - tar_start))
echo "Tar extraction took $tar_duration seconds."

py_start=$SECONDS
python "$SCRIPT_DIR/organize-oc22-trajectories.py"
py_duration=$((SECONDS - py_start))
echo "Python script took $py_duration seconds."
