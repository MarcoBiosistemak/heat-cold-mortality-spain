#!/bin/bash
#SBATCH --job-name=hm_15_reaggregate
#SBATCH --output=slurms/logs/15_reaggregate_%j.out
#SBATCH --error=slurms/logs/15_reaggregate_%j.err
#SBATCH --partition=general
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
# Recompute the province series of some sources from the KEPT raw downloads (no new download unless a raw file is
# missing): forgets their manifests, weights and hourly files, then aggregates every year again.
# Sources: HM_SOURCES (default utci). Run it once, NOT as an array, and only when no 11_exposures task is running.
#   sbatch slurms/15_reaggregate.slurm                                   # UTCI only
#   sbatch --export=ALL,HM_SOURCES=era5land,era5,utci slurms/15_reaggregate.slurm   # e.g. after new population weights
# Then rebuild the panel: sbatch slurms/13_panel.slurm (and 14_exposure_check.slurm after it).
set -euo pipefail
NEED_R=0 NEED_CUDA=0 source slurms/env.sh || exit 1
heatmort exposures --reaggregate --sources "${HM_SOURCES:-utci}"
