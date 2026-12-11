#!/bin/bash
#SBATCH --job-name=xwc-data
#SBATCH --account=nn8106k
#SBATCH --partition=small
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=/cluster/work/projects/nn8106k/siyan/cross-windcast/logs/data_%j.out
# Terrain descriptors and the MET Nordic 1 km target on DOMAIN (scripts/build_terrain.py,
# scripts/build_target.py) on a CPU node. Extra arguments go to build_target.py:
#   sbatch slurm/build_data.slurm --start 2025-04-01 --end 2026-11-30
set -euo pipefail
REPO=/cluster/home/siyan/github/cross-windcast
mkdir -p /cluster/work/projects/nn8106k/siyan/cross-windcast/logs
# as WindCast v1 slurm/cpu_script.slurm: the windcast-x86 env (no torch needed here) around the
# zen5 build of its Python on the CPU nodes
ENV=/cluster/projects/nn8106k/siyan/envs/windcast-x86
ARCH=$(ls -d /cluster/software/NRIS/zen5 2>/dev/null || echo /cluster/software/NRIS/zen4)
BASE=$ARCH/software/Python/3.11.5-GCCcore-13.2.0/bin
V=${TMPDIR:-/tmp}/xwc-venv-$SLURM_JOB_ID
mkdir -p "$V/bin"
ln -sf "$BASE/python3.11" "$V/bin/python"
ln -sfn "$ENV/lib" "$V/lib"
sed "s#^home = .*#home = $BASE#; s#^executable = .*#executable = $BASE/python3.11#" "$ENV/pyvenv.cfg" > "$V/pyvenv.cfg"
cd "$REPO"
export PYTHONPATH="$REPO" OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
"$V/bin/python" -u scripts/build_terrain.py --res 1
"$V/bin/python" -u scripts/build_target.py "$@"
