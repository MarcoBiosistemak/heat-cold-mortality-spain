#!/bin/bash
#SBATCH --job-name=hm_85_retrospective_forecasts
#SBATCH --output=slurms/logs/85_retrospective_forecasts_%A_%a.out
#SBATCH --error=slurms/logs/85_retrospective_forecasts_%A_%a.err
#SBATCH --partition=general
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
# forecasts from archived ECMWF ensembles, issued 2-4 days before each Basque episode of 2023-2026.
set -euo pipefail
NEED_R=0 NEED_CUDA=0 source slurms/env.sh || exit 1
heatmort extend --part bulletin --set bulletin.origins=auto
