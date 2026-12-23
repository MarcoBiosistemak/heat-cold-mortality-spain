#!/bin/bash
#SBATCH --job-name=hm_51_transfer
#SBATCH --output=slurms/logs/51_transfer_%A_%a.out
#SBATCH --error=slurms/logs/51_transfer_%A_%a.err
#SBATCH --partition=general
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --array=0-51
# Leave-one-province-out transfer (one held-out province per array task).
set -euo pipefail
NEED_R=0 NEED_CUDA=0 source slurms/env.sh || exit 1
heatmort validate --part transfer --set models.n_jobs=${SLURM_CPUS_PER_TASK}
