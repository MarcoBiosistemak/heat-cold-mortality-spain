#!/bin/bash
#SBATCH --job-name=hm_71_cmip6
#SBATCH --output=slurms/logs/71_cmip6_%A_%a.out
#SBATCH --error=slurms/logs/71_cmip6_%A_%a.err
#SBATCH --partition=general
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=24:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@900
#SBATCH --open-mode=append
# CMIP6 monthly temperature (CDS projections-cmip6), one (GCM, SSP) per array task; submit_all.sh sets the
# array size (heatmort projections --step download --count-tasks) and throttles it (%2: the CDS queues per user).
# Resumable: resubmit the same array after a timeout or a CDS outage; finished chunks are skipped.
set -euo pipefail
NEED_R=0 NEED_CUDA=0 source slurms/env.sh || exit 1
# requeues itself 15 min before the 24-h limit and continues (slurms/requeue.sh)
source slurms/requeue.sh
run_with_requeue heatmort projections --step download
