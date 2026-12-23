#!/bin/bash
#SBATCH --job-name=hm_82_zones_thresholds
#SBATCH --output=slurms/logs/82_zones_thresholds_%A_%a.out
#SBATCH --error=slurms/logs/82_zones_thresholds_%A_%a.err
#SBATCH --partition=general
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=08:00:00
# zone series consolidated, downscaling regressions, two-tier zone thresholds (training DLNM on 2015-2019) tested on 2023-2026.
set -euo pipefail
NEED_R=0 NEED_CUDA=0 source slurms/env.sh || exit 1
heatmort extend --part zones-consolidate
heatmort extend --part zones-thresholds
