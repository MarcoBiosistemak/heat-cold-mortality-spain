#!/bin/bash
#SBATCH --job-name=hm_52_covid
#SBATCH --output=slurms/logs/52_covid_%A.out
#SBATCH --error=slurms/logs/52_covid_%A.err
#SBATCH --partition=general
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=12:00:00
# COVID stress test: DLNM and GBM frozen on 2015-2019, applied to 2018-2025 with a flexible baseline per test
# year; calibration slopes of the heat and cold terms (all-cause, COVID-adjusted, non-COVID), summer heat
# attribution vs MoMo. Writes outputs/validation/covid_stress*.parquet (shown in the report).
set -euo pipefail
NEED_R=0 NEED_CUDA=0 source slurms/env.sh || exit 1
heatmort validate --part covid --set models.n_jobs=${SLURM_CPUS_PER_TASK}
