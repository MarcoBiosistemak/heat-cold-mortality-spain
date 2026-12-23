#!/bin/bash
#SBATCH --job-name=hm_95_stations
#SBATCH --output=slurms/logs/95_stations_%j.out
#SBATCH --error=slurms/logs/95_stations_%j.err
#SBATCH --partition=general
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
# AEMET station maxima (needs ~/.aemet_api_key, chmod 600) and the zone analysis repeated on station temperature
set -euo pipefail
NEED_R=0 NEED_CUDA=0 source slurms/env.sh || exit 1
if [ ! -s "$HOME/.aemet_api_key" ] && [ -z "${AEMET_API_KEY:-}" ]; then
  echo "no AEMET API key: save it to ~/.aemet_api_key (see the instructions)" >&2; exit 1
fi
heatmort extend --part stations-download
heatmort extend --part stations-eval
