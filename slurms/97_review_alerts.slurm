#!/bin/bash
#SBATCH --job-name=hm_97_review
#SBATCH --output=slurms/logs/97_review_%j.out
#SBATCH --error=slurms/logs/97_review_%j.err
#SBATCH --partition=general
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=08:00:00
# plan algorithm, week-block bootstrap, without 2023, tier levels, threshold-plus-level baseline
set -euo pipefail
NEED_R=0 NEED_CUDA=0 source slurms/env.sh || exit 1
heatmort extend --part zones-review
heatmort extend --part decision-review
