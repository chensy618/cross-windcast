"""Train one configuration (one seed).

    python -m crosswind.train --config configs/base.yaml
    python -m crosswind.train --config configs/base.yaml --set model.backbone.name=fno train.seed=1

Writes OUT_ROOT/runs/<name>/seed<k>/: config.yaml, history.json, best.pt (best validation
value of the training objective: the grid loss, plus the weighted station loss with
train.station_weight > 0), last.pt (the final epoch) and summary.json (parameters, peak GPU memory, time per epoch,
best epoch). train.select (best | last) names the checkpoint that evaluate, predict and
compare_v1 load. Model selection uses the validation split only.
"""
from __future__ import annotations

import argparse
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from crosswind.config import load_config
from crosswind.data.dataset import Sources, WindDataset
from crosswind.data.sources import save_json
from crosswind.models.model import CrossWind, count_parameters
from crosswind.training.metrics import Scores
from crosswind.training.runner import Runner, n_extra


def build(cfg: dict, device, splits=("train", "val")):
    src = Sources(cfg["data"])
    stats = src.stats()
    ds = {s: WindDataset(src, s, stats) for s in splits}
    model = CrossWind(cfg["model"], n_in=len(src.regional.channels), n_terrain=len(src.terrain.names),
                      n_extra=n_extra(cfg, len(src.terrain.names))).to(device)
    return src, stats, ds, model, Runner(model, src, stats, cfg, device)


def run_dir(cfg: dict) -> Path:
    return Path(cfg["data"]["out_root"]) / "runs" / cfg["name"] / f"seed{cfg['train']['seed']}"


def evaluate_loss(runner: Runner, loader, max_batches=None) -> dict:
    runner.model.eval()
    tot, cnt, sc = {}, 0, Scores()
    tg = runner.src.target.grid
    with torch.no_grad():
        for i, b in enumerate(loader):
            if max_batches and i >= max_batches:
                break
            b = runner.to_device(b)
            with torch.autocast(runner.device.type, dtype=torch.bfloat16, enabled=runner.cfg["train"]["amp"] == "bf16"):
                L, pred = runner.losses(b, tg)
            for k, v in L.items():                            # grid, [station,] loss (the objective)
                k = "objective" if k == "loss" else k
                tot[k] = tot.get(k, 0.0) + v.item() * len(b["x"])
            cnt += len(b["x"])
            sc.update(pred * runner.y_std, b["y"])
    return {**{f"{k}_loss": v / max(cnt, 1) for k, v in tot.items()}, **sc.result()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--print-run-dir", action="store_true", help="print the run directory and exit")
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    if args.print_run_dir:
        print(run_dir(cfg))
        return
    T = cfg["train"]
    torch.manual_seed(T["seed"]), np.random.seed(T["seed"]), random.seed(T["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = run_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))

    src, stats, ds, model, runner = build(cfg, device)
    if T.get("init_from"):                                    # stage 8: station fine-tuning
        model.load_state_dict(torch.load(T["init_from"], map_location=device, weights_only=False)["model"])
    n_par = count_parameters(model)
    print(f"{cfg['name']} seed {T['seed']}: {n_par / 1e6:.2f} M parameters, "
          f"train {len(ds['train'])} / val {len(ds['val'])} samples, latent {model.latent.shape}", flush=True)
    kw = dict(batch_size=T["batch_size"], num_workers=T["num_workers"], pin_memory=device.type == "cuda",
              persistent_workers=T["num_workers"] > 0)
    tl = DataLoader(ds["train"], shuffle=True, drop_last=True, **kw)
    vl = DataLoader(ds["val"], shuffle=False, **kw)
    steps = min(len(tl), T.get("max_train_batches") or math.inf)
    opt = torch.optim.AdamW(model.parameters(), lr=T["lr"], weight_decay=T["weight_decay"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=T["lr"], total_steps=int(T["epochs"] * steps))
    tg = src.target.grid
    hist, best = [], math.inf
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for ep in range(T["epochs"]):
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        for i, b in enumerate(tl):
            if i >= steps:
                break
            b = runner.to_device(b)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=T["amp"] == "bf16"):
                L, _ = runner.losses(b, tg)
            opt.zero_grad(set_to_none=True)
            L["loss"].backward()
            if T.get("grad_clip"):
                torch.nn.utils.clip_grad_norm_(model.parameters(), T["grad_clip"])
            opt.step()
            sched.step()
            tot, n = tot + L["loss"].item(), n + 1
        t_train = time.time() - t0
        val = evaluate_loss(runner, vl, T.get("max_val_batches"))
        rec = {"epoch": ep, "train_loss": tot / max(n, 1), **{f"val_{k}": v for k, v in val.items()},
               "time_train_s": t_train, "time_total_s": time.time() - t0}
        hist.append(rec)
        print(f"ep {ep:3d} train {rec['train_loss']:.4f} val {val['objective_loss']:.4f} (grid {val['grid_loss']:.4f}) "
              f"rmse_vec {val.get('rmse_vec', float('nan')):.3f} m/s  {rec['time_total_s']:.0f} s", flush=True)
        ck = {"model": model.state_dict(), "epoch": ep, "cfg": cfg, "stats": stats}
        if val["objective_loss"] < best:
            best = val["objective_loss"]
            torch.save(ck, out / "best.pt")
        torch.save(ck, out / "last.pt")
        save_json(out / "history.json", hist)
    save_json(out / "summary.json", {
        "name": cfg["name"], "seed": T["seed"], "parameters": n_par, "best_val_loss": best,
        "best_epoch": int(np.argmin([h["val_objective_loss"] for h in hist])), "select": T.get("select", "best"),
        "peak_gpu_mem_gb": torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else None,
        "mean_epoch_train_s": float(np.mean([h["time_train_s"] for h in hist]))})


if __name__ == "__main__":
    main()
