#!/bin/bash
#SBATCH --job-name=hm_setup_env
#SBATCH --output=slurms/logs/setup_env_%A.out
#SBATCH --error=slurms/logs/setup_env_%A.err
#SBATCH --partition=general
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:00:00
# One-off environment setup as a batch job (same as `bash slurms/setup_login.sh` on a login node).
# sbatch slurms/setup_env.slurm   |   with deep learning: sbatch --export=ALL,WITH_DL=1 slurms/setup_env.slurm
set -euo pipefail
bash slurms/setup_login.sh

