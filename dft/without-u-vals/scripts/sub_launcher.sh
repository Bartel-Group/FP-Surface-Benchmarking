#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --time=6:00:00
#SBATCH --mem=75gb
#SBATCH --error=_log_launcher.e
#SBATCH --output=_log_launcher.o
#SBATCH --account=cbartel
#SBATCH --job-name=without-u-vals-launcher
#SBATCH --partition=agsmall,msidmc

python launcher.py
