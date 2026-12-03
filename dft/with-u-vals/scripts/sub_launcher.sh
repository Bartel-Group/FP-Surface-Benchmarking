#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --time=8:00:00
#SBATCH --mem=75gb
#SBATCH --error=_log_launcher.e
#SBATCH --output=_log_launcher.o
#SBATCH --account=cbartel
#SBATCH --job-name=with-u-vals-launcher
#SBATCH --partition=agsmall,msidmc

python launcher.py
