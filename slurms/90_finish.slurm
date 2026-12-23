#!/bin/bash
#SBATCH --job-name=hm_90_finish
#SBATCH --output=slurms/logs/90_finish_%A_%a.out
#SBATCH --error=slurms/logs/90_finish_%A_%a.err
#SBATCH --partition=general
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
# merge array parts, write outputs/summary_of_analyses.json.
set -euo pipefail
NEED_R=0 NEED_CUDA=0 source slurms/env.sh || exit 1
heatmort extend --part consolidate
heatmort extend --part summary
