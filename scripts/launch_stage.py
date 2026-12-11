"""Expand a stage sweep (configs/stages/*.yaml) into training runs on top of configs/selected.yaml.

    python scripts/launch_stage.py configs/stages/stage4_network.yaml            # print the commands
    python scripts/launch_stage.py configs/stages/stage4_network.yaml --submit   # sbatch, --per-job runs per GPU job
    python scripts/launch_stage.py configs/stages/stage8_supervision.yaml --only grid --submit

Run names: stage<k>/<variant>[_f<fold>], seed directories below them (OUT_ROOT/runs/...).
"""
import argparse
import shlex
import subprocess
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
SELECTED = REPO / "configs" / "selected.yaml"


def runs(stage_file: Path, only=None):
    S = yaml.safe_load(stage_file.read_text())
    stage = stage_file.stem.split("_")[0]
    base = yaml.safe_load((REPO / "configs" / "base.yaml").read_text())
    out_root = base["data"]["out_root"]
    folds = S.get("folds", [None])
    for name, ovr in S["variants"].items():
        if only and name not in only:
            continue
        for fold in folds:
            run = f"{stage}/{name}" + (f"_f{fold}" if fold is not None else "")
            for seed in S.get("seeds", [0]):
                sets = [o.format(seed=seed, fold=fold, out_root=out_root) for o in ovr]
                yield ["--config", str(SELECTED), "--set", f"name={run}", f"train.seed={seed}", *sets]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage")
    ap.add_argument("--submit", action="store_true")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--per-job", type=int, default=1, help="runs executed one after another in one GPU job")
    args = ap.parse_args()
    cmds = [" ".join(shlex.quote(a) for a in r) for r in runs(Path(args.stage), args.only)]
    for c in cmds:
        print(f"python -m crosswind.train {c}")
    if args.submit:
        for i in range(0, len(cmds), args.per_job):
            subprocess.run(["sbatch", str(REPO / "slurm" / "train.slurm"), *cmds[i:i + args.per_job]], check=True)


if __name__ == "__main__":
    main()
