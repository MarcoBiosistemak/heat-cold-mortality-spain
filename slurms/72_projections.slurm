#!/bin/bash
#SBATCH --job-name=hm_72_proj
#SBATCH --output=slurms/logs/72_projections_%A_%a.out
#SBATCH --error=slurms/logs/72_projections_%A_%a.err
#SBATCH --partition=general
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
# Projections, in three submissions (submit_all.sh chains them):
#   HM_STEP=prep         merge the CMIP6 downloads + deltas, download the EUROPOP2025 population projections
#   HM_STEP=impact       array: task 0 = present + no-climate-change reference, task i = SSP i (all GCMs, periods)
#   HM_STEP=consolidate  outputs/projections/impacts.parquet, decomposition (warming vs ageing), warming maps
set -euo pipefail
NEED_R=0 NEED_CUDA=0 source slurms/env.sh || exit 1
case "${HM_STEP:-prep}" in
  prep) heatmort projections --step climate && heatmort projections --step demography ;;
  impact) heatmort projections --step impact ;;
  consolidate) heatmort projections --step consolidate ;;
  *) echo "unknown HM_STEP=${HM_STEP}" >&2; exit 1 ;;
esac
