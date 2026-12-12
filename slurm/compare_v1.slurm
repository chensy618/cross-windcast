#!/bin/bash
#SBATCH --job-name=xwc-cmp
#SBATCH --account=nn8106k
#SBATCH --partition=accel
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=/cluster/work/projects/nn8106k/siyan/cross-windcast/logs/compare_v1_%j.out
# A trained v2 run against WindCast v1 at the Frost stations (scripts/compare_v1.py), on the
# val and test splits:
#   sbatch slurm/compare_v1.slurm /cluster/work/projects/nn8106k/siyan/cross-windcast/runs/baseline/seed0
#   sbatch --dependency=afterok:<train job> slurm/compare_v1.slurm <run dir>
set -euo pipefail
REPO=/cluster/home/siyan/github/cross-windcast
VENV=/cluster/projects/nn8106k/siyan/envs/wfno-arm312
cd "$REPO"
export PYTHONPATH="$REPO:/cluster/projects/nn8106k/siyan/envs/wfno-arm312-extra" OMP_NUM_THREADS=4 TORCH_DISABLE_NATIVE_JIT=1
for split in val test; do
  "$VENV/bin/python" -u scripts/compare_v1.py --run "$1" --split "$split"
done
