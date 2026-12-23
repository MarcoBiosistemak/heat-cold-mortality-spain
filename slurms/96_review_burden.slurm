#!/bin/bash
#SBATCH --job-name=hm_96_review
#SBATCH --output=slurms/logs/96_review_%j.out
#SBATCH --error=slurms/logs/96_review_%j.err
#SBATCH --partition=general
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=08:00:00
# higher optimum, negative control, unfinished simulation replicates
set -euo pipefail
NEED_R=0 NEED_CUDA=0 source slurms/env.sh || exit 1
heatmort extend --part burden-mmt
heatmort extend --part negctl-burden
heatmort extend --part negctl-placebo
heatmort extend --part sim-missingness
