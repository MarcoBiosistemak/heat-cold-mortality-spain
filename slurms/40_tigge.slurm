#!/bin/bash
#SBATCH --job-name=hm_40_tigge
#SBATCH --output=slurms/logs/40_tigge_%A_%a.out
#SBATCH --error=slurms/logs/40_tigge_%A_%a.err
#SBATCH --partition=general
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=24:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@900
#SBATCH --open-mode=append
#SBATCH --array=0-24%2
# TIGGE ECMWF ensembles from the ECMWF Data Store (dataset tigge-forecasts; needs ECDS access + licence):
# one (year, month) of start dates per array task; GRIB -> province rows -> GRIB deleted.
set -euo pipefail
NEED_R=0 NEED_CUDA=0 source slurms/env.sh || exit 1
# requeues itself 15 min before the 24-h limit and continues (slurms/requeue.sh)
source slurms/requeue.sh
run_with_requeue heatmort forecast --step tigge-download
