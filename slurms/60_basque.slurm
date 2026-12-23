#!/bin/bash
#SBATCH --job-name=hm_60_basque
#SBATCH --output=slurms/logs/60_basque_%A.out
#SBATCH --error=slurms/logs/60_basque_%A.err
#SBATCH --partition=general
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
# Basque case study: foehn bursts, galernas, sustained heat (hourly ERA5-Land) vs Mediterranean provinces.
set -euo pipefail
NEED_R=0 NEED_CUDA=0 source slurms/env.sh || exit 1
heatmort basque
