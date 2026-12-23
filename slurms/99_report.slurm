#!/bin/bash
#SBATCH --job-name=hm_99_report
#SBATCH --output=slurms/logs/99_report_%A.out
#SBATCH --error=slurms/logs/99_report_%A.err
#SBATCH --partition=general
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
# Consolidate every part file, validation comparisons (CV scores, DM tests, DLNM-ML agreement, MoMo and EDeS
# checks, negative controls, simulation summary), the final report and the storage report.
set -euo pipefail
NEED_R=0 NEED_CUDA=0 source slurms/env.sh || exit 1
heatmort consolidate
heatmort validate --part sim-aggregate
heatmort validate --part negative-control
heatmort validate --part compare
heatmort report
heatmort storage
heatmort prune   # dry run: lists transient files; rerun with --apply to delete
