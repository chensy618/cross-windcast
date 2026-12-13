"""Evaluate a trained run on a split (default test).

    python -m crosswind.evaluate --run OUT_ROOT/runs/baseline/seed0 [--split test] [--max-samples 400]

1. Grid: the 1 km prediction vs MET Nordic v4 (masked), with the raw MEPS, AROME-Arctic and
   their mean (bilinear to 1 km) as baselines.
2. Stations: the decoder queried at the station positions vs Frost observations, for the
   stations of the training groups and of the held-out groups (holdout_groups) separately,
   with the same baselines (bilinear from 2.5 km).
3. Resolution transfer (zero-shot, the same weights): predictions at every eval.resolutions_km
     full domain (resolutions >= the target's): restricted (area mean) to eval.common_res_km,
       scored against MET Nordic restricted the same way, and against the prediction at the
       training resolution (discretization consistency);
     window eval.fine_window (all resolutions): each prediction and the training-resolution
       prediction are restricted to the coarser of their two grids, and scored against each
       other and against MET Nordic restricted the same way (never upsampled).
   MET Nordic is a 1 km model-derived reference: below 1 km only consistency is measured,
   not accuracy.
4. Cost: parameters, peak GPU memory, encode / decode time per sample at each resolution.

Writes <run>/eval_<split>.json.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from crosswind.config import checkpoint_path
from crosswind.data.dataset import WindDataset
from crosswind.data.sources import save_json
from crosswind.grid import DOMAIN, Grid, sample
from crosswind.models.model import count_parameters
from crosswind.train import build
from crosswind.training.metrics import Scores


def window_at(rect: Grid, res_km: float) -> Grid:
    nx, ny = int(round(rect.Lx / res_km)), int(round(rect.Ly / res_km))
    return Grid(rect.x0, rect.y0, rect.Lx, rect.Ly, nx, ny)


def fine_rect(cfg: dict) -> Grid:
    x, y, w, h = cfg["eval"]["fine_window"]
    coarse = max(cfg["eval"]["resolutions_km"])
    return DOMAIN.at_resolution(coarse).window(x, y, w, h)


def restrict(field: torch.Tensor, grid: Grid, to: Grid) -> torch.Tensor:
    """Area-mean restriction between grids of the same rectangle (antialiased resampling)."""
    return sample(field, grid, to)


def restrict_ref(y: torch.Tensor, grid: Grid, to: Grid) -> torch.Tensor:
    """Restriction of a reference with missing values: NaN where any source cell is missing."""
    ok = restrict(torch.isfinite(y).all(1, keepdim=True).float(), grid, to) > 0.999
    yc = restrict(torch.nan_to_num(y, nan=0.0), grid, to)
    return torch.where(ok, yc, torch.full_like(yc, float("nan")))


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--transfer-every", type=int, default=4, help="resolution transfer on every k-th sample")
    ap.add_argument("--batch-size", type=int, default=2)
    args = ap.parse_args()
    run = Path(args.run)
    ck = torch.load(checkpoint_path(run), map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    src, stats, _, model, runner = build(cfg, device, splits=())
    model.load_state_dict(ck["model"])
    model.eval()
    ds = WindDataset(src, args.split, stats)
    if args.max_samples and len(ds) > args.max_samples:
        ds.idx = ds.idx[np.linspace(0, len(ds.idx) - 1, args.max_samples).astype(int)]
    dl = DataLoader(ds, batch_size=args.batch_size, num_workers=4)
    E = cfg["eval"]
    hw = E["high_wind_ms"]
    tg = src.target.grid
    mu = torch.tensor(stats["x_mean"], device=device)[None, :, None, None]
    sd = torch.tensor(stats["x_std"], device=device)[None, :, None, None]
    nf = len(cfg["data"]["fields"])
    names = list(cfg["data"]["models"])

    st = src.stations
    hold = np.isin(st.groups, cfg["data"].get("holdout_groups", []))
    st_sets = {"train_groups": st.inside & ~hold, "holdout_groups": st.inside & hold}
    st_xy = torch.from_numpy(st.xy).to(device)

    res = sorted(E["resolutions_km"], reverse=True)
    ref_res = cfg["data"]["target_res_km"]
    common = DOMAIN.at_resolution(E["common_res_km"])
    rect = fine_rect(cfg)
    win1 = window_at(rect, ref_res)
    full_q = {r: DOMAIN.at_resolution(r) for r in res if r >= ref_res}
    win_q = {r: window_at(rect, r) for r in res}

    grid_sc = {k: Scores(hw) for k in ["model", *names, "mean"]}
    st_sc = {s: {k: Scores(hw) for k in ["model", *names, "mean"]} for s in st_sets}
    tr_sc = {f"{reg}_{r}": {"vs_metnordic": Scores(hw), "vs_ref": Scores(hw)}
             for reg, qs in (("full", full_q), ("window", win_q)) for r in qs}
    timing = {"encode": [], **{f"decode_full_{r}": [] for r in full_q}, **{f"decode_window_{r}": [] for r in win_q}}
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=cfg["train"]["amp"] == "bf16"):
        k = 0
        for b in dl:
            b = runner.to_device(b)
            sync(device)
            t0 = time.time()
            z = runner.encode(b)
            sync(device)
            timing["encode"].append((time.time() - t0) / len(b["x"]))
            raw = b["x"] * sd + mu
            fc = {m: raw[:, i * nf:i * nf + 2] for i, m in enumerate(names)} | {"mean": b["uv"]}

            # 1. grid at the training resolution
            p1 = runner.predict(b, tg, z)
            grid_sc["model"].update(p1, b["y"])
            for m, f in fc.items():
                grid_sc[m].update(sample(f.float(), DOMAIN, tg), b["y"])

            # 2. stations
            ps = runner.predict(b, st_xy, z)                                  # (B, 2, S)
            obs = b["obs"].transpose(1, 2)
            for s, sel in st_sets.items():
                if not sel.any():
                    continue
                st_sc[s]["model"].update(ps[..., sel], obs[..., sel])
                for m, f in fc.items():
                    st_sc[s][m].update(sample(f.float(), DOMAIN, st_xy[torch.from_numpy(sel).to(device)]), obs[..., sel])

            # 3. resolution transfer
            if k % args.transfer_every == 0:
                y_c = restrict_ref(b["y"], tg, common)
                ref_c = restrict(p1, tg, common)
                for r, q in full_q.items():
                    sync(device)
                    t0 = time.time()
                    p = runner.predict(b, q, z)
                    sync(device)
                    timing[f"decode_full_{r}"].append((time.time() - t0) / len(b["x"]))
                    pc = restrict(p, q, common)
                    tr_sc[f"full_{r}"]["vs_metnordic"].update(pc, y_c)
                    tr_sc[f"full_{r}"]["vs_ref"].update(pc, ref_c)
                y_w = sample(b["y"], tg, win1, mode="nearest")
                ref_w = runner.predict(b, win1, z)
                for r, q in win_q.items():
                    sync(device)
                    t0 = time.time()
                    p = runner.predict(b, q, z)
                    sync(device)
                    timing[f"decode_window_{r}"].append((time.time() - t0) / len(b["x"]))
                    cg = window_at(rect, max(r, ref_res))                   # the coarser of the two grids
                    pw = restrict(p, q, cg)
                    tr_sc[f"window_{r}"]["vs_metnordic"].update(pw, restrict_ref(y_w, win1, cg))
                    tr_sc[f"window_{r}"]["vs_ref"].update(pw, restrict(ref_w, win1, cg))
            k += 1

    out = {"run": str(run), "split": args.split, "n_samples": len(ds), "epoch": ck["epoch"],
           "parameters": count_parameters(model),
           "peak_gpu_mem_gb": torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else None,
           "grid_1km": {k: v.result() for k, v in grid_sc.items()},
           "stations": {s: {k: v.result() for k, v in d.items()} for s, d in st_sc.items()},
           "transfer": {k: {kk: vv.result() for kk, vv in d.items()} for k, d in tr_sc.items()},
           "time_s_per_sample": {k: float(np.mean(v)) if v else None for k, v in timing.items()},
           "fine_window": [rect.x0, rect.y0, rect.Lx, rect.Ly]}
    save_json(run / f"eval_{args.split}.json", out)
    g = out["grid_1km"]
    print(f"grid 1 km rmse_vec: model {g['model'].get('rmse_vec', float('nan')):.3f}  "
          + "  ".join(f"{m} {g[m].get('rmse_vec', float('nan')):.3f}" for m in [*names, "mean"]))
    for kk, d in out["transfer"].items():
        print(f"{kk:>14}: vs MET Nordic {d['vs_metnordic'].get('rmse_vec', float('nan')):.3f}  "
              f"vs {ref_res} km prediction {d['vs_ref'].get('rmse_vec', float('nan')):.3f}")


if __name__ == "__main__":
    main()
