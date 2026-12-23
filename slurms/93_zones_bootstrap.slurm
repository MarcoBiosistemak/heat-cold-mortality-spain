#!/bin/bash
#SBATCH --job-name=hm_93_zboot
#SBATCH --output=slurms/logs/93_zboot_%j.out
#SBATCH --error=slurms/logs/93_zboot_%j.err
#SBATCH --partition=general
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
# cluster-bootstrap intervals for the alert rules; rules compared at equal alert days
set -euo pipefail
NEED_R=0 NEED_CUDA=0 source slurms/env.sh || exit 1
heatmort extend --part zones-bootstrap
