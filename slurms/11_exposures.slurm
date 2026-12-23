#!/bin/bash
#SBATCH --job-name=hm_11_exposures
#SBATCH --output=slurms/logs/11_exposures_%A_%a.out
#SBATCH --error=slurms/logs/11_exposures_%A_%a.err
#SBATCH --partition=general
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --array=0-12%3
#SBATCH --requeue
#SBATCH --signal=B:USR1@900
#SBATCH --open-mode=append
# ERA5-Land hourly (+ ERA5 0.25 fallback for Ceuta/Melilla, + UTCI) for ONE year per array task:
# monthly requests -> hourly province means -> raw file deleted -> one hourly parquet per year.
# Resumable: completed months are in interim/manifest_<source>.json. A year needs ~36-48 CDS requests and the CDS
# queue sets the pace (13-40 min per request on 23 Oct 2026), so a year can exceed one run: 15 min before the
# 24-h limit the task requeues itself (slurms/requeue.sh) and continues where it stopped, with the same job id.
# Array size = number of exposure years (printed by submit_all.sh); %3 keeps CDS requests polite.
set -euo pipefail
NEED_R=0 NEED_CUDA=0 source slurms/env.sh || exit 1
source slurms/requeue.sh
run_with_requeue heatmort exposures --sources era5land,utci,era5
