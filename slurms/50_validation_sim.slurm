#!/bin/bash
#SBATCH --job-name=hm_50_validation_sim
#SBATCH --output=slurms/logs/50_validation_sim_%A_%a.out
#SBATCH --error=slurms/logs/50_validation_sim_%A_%a.err
#SBATCH --partition=general
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --array=0-239
# Known-truth simulation: one (scenario, replicate chunk) per array task (size from
# `heatmort validate --part sim --count-tasks`).
set -euo pipefail
NEED_R=0 NEED_CUDA=0 source slurms/env.sh || exit 1
heatmort validate --part sim
