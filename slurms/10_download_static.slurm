#!/bin/bash
#SBATCH --job-name=hm_10_download_static
#SBATCH --output=slurms/logs/10_download_static_%A.out
#SBATCH --error=slurms/logs/10_download_static_%A.err
#SBATCH --partition=general
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=04:00:00
# Static inputs + MoMo: GISCO NUTS3 polygons, INE population (Eurostat fallback), Eurostat Census 2021 1-km grid
# (total + 65+; GHSL 2020 as fallback/comparison; zips deleted), INE EDeS, ISCIII COVID deaths, optional ERVISS flu;
# MoMo daily CSV (gzipped, one copy).
set -euo pipefail
NEED_R=0 NEED_CUDA=0 source slurms/env.sh || exit 1
heatmort download static
heatmort download momo
heatmort momo
heatmort storage
