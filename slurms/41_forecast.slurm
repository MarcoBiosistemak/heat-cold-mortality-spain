#!/bin/bash
#SBATCH --job-name=hm_41_forecast
#SBATCH --output=slurms/logs/41_forecast_%A.out
#SBATCH --error=slurms/logs/41_forecast_%A.err
#SBATCH --partition=general
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=12:00:00
# Forecasting on the shared folds: ERA5 perfect forecast, bias-corrected TIGGE ensembles (if downloaded),
# scores (AUC with DeLong CIs for E1/E2/E3, CRPS, Brier skill, paired tests).
set -euo pipefail
NEED_R=0 NEED_CUDA=0 source slurms/env.sh || exit 1
heatmort forecast --step perfect
heatmort forecast --step ecmwf
heatmort forecast --step evaluate
