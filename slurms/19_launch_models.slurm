#!/bin/bash
#SBATCH --job-name=hm_19_launch
#SBATCH --output=slurms/logs/19_launch_%j.out
#SBATCH --error=slurms/logs/19_launch_%j.err
#SBATCH --partition=general
#SBATCH --qos=regular
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:30:00
# Submitted by submit_all.sh after the data stage: counts the array tasks (they depend on the panel and
# folds) and submits the model, forecasting, validation and report jobs with their dependencies.
set -euo pipefail
NEED_R=0 source slurms/env.sh || exit 1
bash slurms/submit_all.sh --stage models ${HM_SUBMIT_FLAGS:-}
