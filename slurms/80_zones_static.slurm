#!/bin/bash
#SBATCH --job-name=hm_80_zones_static
#SBATCH --output=slurms/logs/80_zones_static_%A_%a.out
#SBATCH --error=slurms/logs/80_zones_static_%A_%a.err
#SBATCH --partition=general
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
# Meteoalerta zones (AEMET municipality list + GISCO LAU polygons), census cells per zone, zone populations, Anexo II matching. Needs internet. Check interim/zones/zones_check.json.
set -euo pipefail
NEED_R=0 NEED_CUDA=0 source slurms/env.sh || exit 1
heatmort extend --part zones-static
