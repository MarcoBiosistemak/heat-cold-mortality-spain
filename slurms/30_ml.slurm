#!/bin/bash
#SBATCH --job-name=hm_30_ml
#SBATCH --output=slurms/logs/30_ml_%A_%a.out
#SBATCH --error=slurms/logs/30_ml_%A_%a.err
#SBATCH --partition=general
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --array=0-102
# ML challengers: array over (model x fold) CV tasks and (model x bootstrap chunk) attribution tasks.
# Array size from `heatmort ml --count-tasks` (submit_all.sh sets it).
set -euo pipefail
NEED_R=0 NEED_CUDA=0 source slurms/env.sh || exit 1
heatmort ml --set models.n_jobs=${SLURM_CPUS_PER_TASK}
