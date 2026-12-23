#!/bin/bash
#SBATCH --job-name=hm_54_leak
#SBATCH --output=slurms/logs/54_leakage_audit_%j.out
#SBATCH --error=slurms/logs/54_leakage_audit_%j.err
#SBATCH --partition=general
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=1-00:00:00
# Leakage audit (canary tests): every model of the shared comparison is refitted on altered copies of the panel
# (same data again; test-year + future deaths scrambled; test-year + future exposures scrambled; forecasting: deaths
# after a cut date scrambled) and must give identical fits / predictions where it should. Single-threaded fits
# (determinism), hence the long time limit. Writes outputs/validation/leakage_canary.{parquet,json}.
set -euo pipefail
NEED_R=0 NEED_CUDA=0 source slurms/env.sh || exit 1
heatmort validate --part leakage
