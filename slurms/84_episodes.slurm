#!/bin/bash
#SBATCH --job-name=hm_84_episodes
#SBATCH --output=slurms/logs/84_episodes_%A_%a.out
#SBATCH --error=slurms/logs/84_episodes_%A_%a.err
#SBATCH --partition=general
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
# heat-wave episodes per province (P95, >= 3 days), observed excess, attributable deaths with joint draws, forecasts before each episode.
set -euo pipefail
NEED_R=0 NEED_CUDA=0 source slurms/env.sh || exit 1
heatmort extend --part episodes
