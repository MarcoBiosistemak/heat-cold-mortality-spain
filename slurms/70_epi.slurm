#!/bin/bash
#SBATCH --job-name=hm_70_epi
#SBATCH --output=slurms/logs/70_epi_%j.out
#SBATCH --error=slurms/logs/70_epi_%j.err
#SBATCH --partition=general
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=08:00:00
# Epidemiological layer (after the DLNM, and after the projections when they ran): descriptives by province and
# CCAA, exposure–mortality associations for every climatic/environmental feature, risk by age/sex/CCAA,
# similarity clusters, effect modifiers (meta-regression), health-system lens (burden vs capacity, alert
# thresholds, future alert days). Writes outputs/epi/*.parquet. Rerun alone after editing inputs/*.csv:
#   sbatch slurms/70_epi.slurm      (or: heatmort epi --part health_system,modifiers)
set -euo pipefail
NEED_R=0 NEED_CUDA=0 source slurms/env.sh || exit 1
heatmort epi
