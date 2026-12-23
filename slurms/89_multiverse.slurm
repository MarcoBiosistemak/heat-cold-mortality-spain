#!/bin/bash
#SBATCH --job-name=hm_89_multiverse
#SBATCH --output=slurms/logs/89_multiverse_%A_%a.out
#SBATCH --error=slurms/logs/89_multiverse_%A_%a.err
#SBATCH --partition=general
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=16:00:00
#SBATCH --array=0-47
# specification curve: 576 specifications in 48 chunks.
set -euo pipefail
NEED_R=0 NEED_CUDA=0 source slurms/env.sh || exit 1
heatmort extend --part multiverse
