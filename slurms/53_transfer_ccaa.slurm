#!/bin/bash
#SBATCH --job-name=hm_53_loco
#SBATCH --output=slurms/logs/53_transfer_ccaa_%A_%a.out
#SBATCH --error=slurms/logs/53_transfer_ccaa_%A_%a.err
#SBATCH --partition=general
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --array=0-18
# Leave-one-autonomous-community-out (one held-out regional health system per array task): DLNM pooled from
# the rest of Spain and GBM trained without the held-out provinces predict them. Read with 99_report.
set -euo pipefail
NEED_R=0 NEED_CUDA=0 source slurms/env.sh || exit 1
heatmort validate --part transfer-ccaa --set models.n_jobs=${SLURM_CPUS_PER_TASK}
