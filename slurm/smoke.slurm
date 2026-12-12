#!/bin/bash
#SBATCH --job-name=xwc-smoke
#SBATCH --account=nn8106k
#SBATCH --partition=accel
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=/cluster/work/projects/nn8106k/siyan/cross-windcast/logs/smoke_%j.out
# Unit tests, then the full-size baseline for a few batches on the GPU (memory / speed check).
set -euo pipefail
REPO=/cluster/home/siyan/github/cross-windcast
VENV=/cluster/projects/nn8106k/siyan/envs/wfno-arm312
cd "$REPO"
export PYTHONPATH="$REPO:/cluster/projects/nn8106k/siyan/envs/wfno-arm312-extra" OMP_NUM_THREADS=4 TORCH_DISABLE_NATIVE_JIT=1
"$VENV/bin/python" -m pytest -q tests
"$VENV/bin/python" -u -m crosswind.train --config configs/base.yaml --set name=smoke_gpu train.epochs=1 \
    train.max_train_batches=20 train.max_val_batches=5
"$VENV/bin/python" -u -m crosswind.evaluate --run /cluster/work/projects/nn8106k/siyan/cross-windcast/runs/smoke_gpu/seed0 \
    --split val --max-samples 8 --transfer-every 2
# 300 m field over the whole domain (one lead, tiled decoding) and a point query
"$VENV/bin/python" -u -m crosswind.predict --run /cluster/work/projects/nn8106k/siyan/cross-windcast/runs/smoke_gpu/seed0 \
    --init 2026-10-05T00 --leads 12 --res 0.3 --out /cluster/work/projects/nn8106k/siyan/cross-windcast/runs/smoke_gpu/seed0/field_300m.nc
"$VENV/bin/python" -u -m crosswind.predict --run /cluster/work/projects/nn8106k/siyan/cross-windcast/runs/smoke_gpu/seed0 \
    --init 2026-10-05T00 --leads 0 12 24 --lonlat 18.95,69.65 17.4,68.4 \
    --out /cluster/work/projects/nn8106k/siyan/cross-windcast/runs/smoke_gpu/seed0/points.csv
cat /cluster/work/projects/nn8106k/siyan/cross-windcast/runs/smoke_gpu/seed0/points.csv
