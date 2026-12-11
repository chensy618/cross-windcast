#!/bin/bash
#SBATCH --job-name=xwc-train
#SBATCH --account=nn8106k
#SBATCH --partition=accel
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=12:00:00
#SBATCH --output=/cluster/work/projects/nn8106k/siyan/cross-windcast/logs/train_%j.out
# Each argument is the argument string of one training run (crosswind.train), executed one
# after another on the same GPU, followed by its evaluation on $EVAL_SPLIT (default val: stage
# selection uses validation data only; evaluate the final configuration with EVAL_SPLIT=test):
#   sbatch slurm/train.slurm "--config configs/base.yaml" "--config configs/base.yaml --set train.seed=1"
# scripts/launch_stage.py builds these strings from a stage sweep.
set -euo pipefail
ulimit -c 0
REPO=/cluster/home/siyan/github/cross-windcast
VENV=/cluster/projects/nn8106k/siyan/envs/wfno-arm312
OUT=/cluster/work/projects/nn8106k/siyan/cross-windcast
mkdir -p "$OUT/logs"
cd "$REPO"
export PYTHONPATH="$REPO:/cluster/projects/nn8106k/siyan/envs/wfno-arm312-extra" OMP_NUM_THREADS=4 TORCH_DISABLE_NATIVE_JIT=1
"$VENV/bin/python" -c "import torch; assert torch.cuda.is_available()" || exit 2
for args in "$@"; do
  echo "=== $(date -Is) train $args"
  rundir=$(eval "$VENV/bin/python" -m crosswind.train $args --print-run-dir)
  if eval srun "$VENV/bin/python" -u -m crosswind.train $args; then
    echo "=== $(date -Is) eval $rundir"
    srun "$VENV/bin/python" -u -m crosswind.evaluate --run "$rundir" --split "${EVAL_SPLIT:-val}" || echo "=== EVAL FAILED: $rundir"
  else
    echo "=== FAILED: $args"
  fi
done
