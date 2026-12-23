#!/bin/bash
#SBATCH --job-name=hm_12_cams
#SBATCH --output=slurms/logs/12_cams_%A_%a.out
#SBATCH --error=slurms/logs/12_cams_%A_%a.err
#SBATCH --partition=general
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --array=0-12%2
#SBATCH --requeue
#SBATCH --signal=B:USR1@900
#SBATCH --open-mode=append
# CAMS European air-quality reanalyses (O3, PM2.5, PM10, NO2), one year per array task (ADS). Large monthly
# full-domain files when the ADS refuses the sub-area: each is cropped to Spain and deleted immediately.
# Requeues itself 15 min before the 24-h limit and continues (slurms/requeue.sh).
set -euo pipefail
NEED_R=0 NEED_CUDA=0 source slurms/env.sh || exit 1
source slurms/requeue.sh
run_with_requeue heatmort exposures --sources cams
