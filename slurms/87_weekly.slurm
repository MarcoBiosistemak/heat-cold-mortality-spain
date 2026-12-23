#!/bin/bash
#SBATCH --job-name=hm_87_weekly
#SBATCH --output=slurms/logs/87_weekly_%A_%a.out
#SBATCH --error=slurms/logs/87_weekly_%A_%a.err
#SBATCH --partition=general
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=06:00:00
#SBATCH --array=0-15
# weekly-aggregation experiment (4 lag profiles x 4 chunks of 5 replicates).
set -euo pipefail
NEED_R=0 NEED_CUDA=0 source slurms/env.sh || exit 1
heatmort extend --part weekly
