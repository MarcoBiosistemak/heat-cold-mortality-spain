#!/bin/bash
#SBATCH --job-name=hm_94_vintage
#SBATCH --output=slurms/logs/94_vintage_%j.out
#SBATCH --error=slurms/logs/94_vintage_%j.err
#SBATCH --partition=general
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=12:00:00
# ECMWF forecasts re-levelled with deaths >= 60 days old; decision analysis; cluster-bootstrap intervals for all sources
set -euo pipefail
NEED_R=0 NEED_CUDA=0 source slurms/env.sh || exit 1
heatmort extend --part decision-vintage
