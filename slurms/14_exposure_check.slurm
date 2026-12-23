#!/bin/bash
#SBATCH --job-name=hm_14_exposure_check
#SBATCH --output=slurms/logs/14_exposure_check_%A.out
#SBATCH --error=slurms/logs/14_exposure_check_%A.err
#SBATCH --partition=general
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=04:00:00
# Quality of the climate-to-population matching: census grid vs INE, census vs GHSL weights, what 65+ weights
# change, elevation (lapse-rate) diagnostic with ETOPO 2022, optional AEMET station comparison (needs ~/.aemetrc;
# resumable: rerun after a timeout). Writes outputs/exposure_quality/ (shown in the report).
set -euo pipefail
NEED_R=0 NEED_CUDA=0 source slurms/env.sh || exit 1
heatmort exposure-check
