#!/bin/bash
#SBATCH --job-name=hm_92_burden
#SBATCH --output=slurms/logs/92_burden_%j.out
#SBATCH --error=slurms/logs/92_burden_%j.err
#SBATCH --partition=general
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
# heat and cold deaths on extreme vs moderate days; summer windows; influenza-adjusted cold
set -euo pipefail
NEED_R=0 NEED_CUDA=0 source slurms/env.sh || exit 1
heatmort extend --part burden-split
heatmort extend --part flu-cold
