#!/bin/bash
#SBATCH --job-name=hm_01_smoke
#SBATCH --output=slurms/logs/01_smoke_%A.out
#SBATCH --error=slurms/logs/01_smoke_%A.err
#SBATCH --partition=general
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
# Whole chain on 2 provinces x 2 years with SYNTHETIC inputs in the real file layouts (minutes).
# Read ${HEATMORT_DATA}/smoke_synthetic/outputs/SMOKE_REPORT.md afterwards (synthetic runs have their own folder).
set -euo pipefail
NEED_R=1 NEED_CUDA=0 source slurms/env.sh || exit 1
heatmort smoke --set models.deep.accelerator=cpu
heatmort storage --smoke --synthetic
