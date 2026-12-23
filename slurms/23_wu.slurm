#!/bin/bash
#SBATCH --job-name=hm_23_wu
#SBATCH --output=slurms/logs/23_wu_%A.out
#SBATCH --error=slurms/logs/23_wu_%A.err
#SBATCH --partition=general
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=08:00:00
# The last two steps of 21_dlnm_cv on their own (Wu et al. daily vs weekly; optional R-INLA DLNM), for a rerun
# after the DLNM cross-validation has already finished.
set -euo pipefail
NEED_R=1 NEED_CUDA=0 source slurms/env.sh || exit 1
heatmort wu
heatmort dlnm --stage inla || true
