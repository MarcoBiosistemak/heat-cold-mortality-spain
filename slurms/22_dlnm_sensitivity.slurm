#!/bin/bash
#SBATCH --job-name=hm_22_sens
#SBATCH --output=slurms/logs/22_dlnm_sensitivity_%j.out
#SBATCH --error=slurms/logs/22_dlnm_sensitivity_%j.err
#SBATCH --partition=general
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=12:00:00
# Two-stage DLNM under alternative specifications (dlnm.sensitivity): lag 0-28, the Janoš et al. 2025 specification
# (fit 2015-2019, no holiday term, meta-predictors mean/IQR/share 80+), 6 and 10 df/year for season. Writes
# outputs/dlnm/sensitivity_*.parquet (read by 70_epi for the published-estimate benchmark, and by the report).
set -euo pipefail
NEED_R=0 NEED_CUDA=0 source slurms/env.sh || exit 1
heatmort dlnm --stage sensitivity
