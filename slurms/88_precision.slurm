#!/bin/bash
#SBATCH --job-name=hm_88_precision
#SBATCH --output=slurms/logs/88_precision_%A_%a.out
#SBATCH --error=slurms/logs/88_precision_%A_%a.err
#SBATCH --partition=general
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=16:00:00
#SBATCH --array=0-6
# precision of province estimates vs years of data (k = 1,2,3,4,5,6,8 years; 10 random year sets each).
set -euo pipefail
NEED_R=0 NEED_CUDA=0 source slurms/env.sh || exit 1
heatmort extend --part precision
