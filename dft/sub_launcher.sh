#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --time=8:00:00
#SBATCH --mem=75gb
#SBATCH --account=cbartel
#SBATCH --job-name=dft-launcher
#SBATCH --partition=msismall,msidmc
#SBATCH --output=_log_launcher_%j.o
#SBATCH --error=_log_launcher_%j.e

# Run from dft/:  sbatch sub_launcher.sh with-u-vals [--launch]
#                 sbatch sub_launcher.sh without-u-vals [--launch]

DFT_DIR="${SLURM_SUBMIT_DIR:-$(dirname "$(realpath "$0")")}"
SET="$1"; shift
cd "$DFT_DIR/$SET/scripts" && python "$DFT_DIR/launcher.py" "$SET" "$@"
