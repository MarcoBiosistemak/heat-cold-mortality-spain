#!/bin/bash
#SBATCH --job-name=hm_81_zones_exposure
#SBATCH --output=slurms/logs/81_zones_exposure_%A_%a.out
#SBATCH --error=slurms/logs/81_zones_exposure_%A_%a.err
#SBATCH --partition=general
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --array=0-11
# zone daily temperatures from the kept raw ERA5-Land files, one year (2015..2026) per task.
set -euo pipefail
NEED_R=0 NEED_CUDA=0 source slurms/env.sh || exit 1
heatmort extend --part zones-exposure
