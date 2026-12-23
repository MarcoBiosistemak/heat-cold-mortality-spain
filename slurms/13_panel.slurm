#!/bin/bash
#SBATCH --job-name=hm_13_panel
#SBATCH --output=slurms/logs/13_panel_%A.out
#SBATCH --error=slurms/logs/13_panel_%A.err
#SBATCH --partition=general
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
# Local-day exposures (one file per year), panel (one parquet), shared folds, storage report.
set -euo pipefail
NEED_R=0 NEED_CUDA=0 source slurms/env.sh || exit 1
heatmort daily
heatmort momo
heatmort panel
heatmort folds
heatmort storage
