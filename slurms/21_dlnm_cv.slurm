#!/bin/bash
#SBATCH --job-name=hm_21_dlnm_cv
#SBATCH --output=slurms/logs/21_dlnm_cv_%A.out
#SBATCH --error=slurms/logs/21_dlnm_cv_%A.err
#SBATCH --partition=general
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=08:00:00
# Consolidate the DLNM parts; out-of-sample DLNM predictions on the shared folds; Wu et al. daily vs weekly;
# optional R-INLA hierarchical DLNM (skipped cleanly if INLA is missing).
set -euo pipefail
NEED_R=1 NEED_CUDA=0 source slurms/env.sh || exit 1
heatmort consolidate
heatmort dlnm --stage cv
heatmort wu
heatmort dlnm --stage inla || true
