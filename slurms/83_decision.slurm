#!/bin/bash
#SBATCH --job-name=hm_83_decision
#SBATCH --output=slurms/logs/83_decision_%A_%a.out
#SBATCH --error=slurms/logs/83_decision_%A_%a.err
#SBATCH --partition=general
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=08:00:00
# forecast reliability, relative economic value, net benefit, alert-budget comparison (uses the TIGGE ensembles and the zone tiers).
set -euo pipefail
NEED_R=0 NEED_CUDA=0 source slurms/env.sh || exit 1
heatmort extend --part decision
