#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=1:00:00
#SBATCH --mem=10G
#SBATCH --account=cbartel
#SBATCH --job-name=reoriented-bulks-launcher
#SBATCH --partition=msismall,msidmc
#SBATCH --output=_log_launcher_%j.o
#SBATCH --error=_log_launcher_%j.e

# Run from reoriented-bulks/:  sbatch sub_launcher.sh <set> [--launch]
# Sets: {standard,reoriented}-{kspacing,ld30}-{with-u,without-u}; see launcher.py.

BULKS_DIR="${SLURM_SUBMIT_DIR:-$(dirname "$(realpath "$0")")}"
SET="$1"; shift
cd "$BULKS_DIR/$SET/scripts" && python "$BULKS_DIR/launcher.py" "$SET" "$@"
