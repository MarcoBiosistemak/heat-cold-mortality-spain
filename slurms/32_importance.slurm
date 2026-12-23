#!/bin/bash
#SBATCH --job-name=hm_32_importance
#SBATCH --output=slurms/logs/32_importance_%A_%a.out
#SBATCH --error=slurms/logs/32_importance_%A_%a.err
#SBATCH --partition=general
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --array=0-59
# Grouped permutation importance on the TEST years (heatmort.validation.importance): one task per (model, fold),
# the DLNM included; each task refits the model on the fold's canonical training cases exactly as the CV did and
# shuffles each feature group within province x month of the test year. Array size from
# `heatmort validate --part importance --count-tasks`. Summary: `heatmort validate --part importance-summary`.
set -euo pipefail
NEED_R=0 NEED_CUDA=0 source slurms/env.sh || exit 1
heatmort validate --part importance --set models.n_jobs=${SLURM_CPUS_PER_TASK}
