#!/bin/bash
#SBATCH --job-name=hm_86_mechanisms
#SBATCH --output=slurms/logs/86_mechanisms_%A_%a.out
#SBATCH --error=slurms/logs/86_mechanisms_%A_%a.err
#SBATCH --partition=general
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=16:00:00
#SBATCH --array=0-9
# learned vs true exposure-response of LightGBM / monotone LightGBM on known-truth data (3 replicates per task).
set -euo pipefail
NEED_R=0 NEED_CUDA=0 source slurms/env.sh || exit 1
heatmort extend --part mechanisms
