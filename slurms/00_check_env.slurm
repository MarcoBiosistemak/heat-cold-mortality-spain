#!/bin/bash
#SBATCH --job-name=hm_00_check_env
#SBATCH --output=slurms/logs/00_check_env_%A.out
#SBATCH --error=slurms/logs/00_check_env_%A.err
#SBATCH --partition=general
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:20:00
# Environment, credentials (never printed), reachability of CDS/ADS/ECDS/MoMo/INE/GISCO/GHSL from a COMPUTE node, storage.
set -euo pipefail
NEED_R=1 NEED_CUDA=0 source slurms/env.sh || exit 1
heatmort check
