"""Streaming wind scores. Predictions and references are (..., 2, *) with the (u, v) axis at
dim 1; NaN in the reference marks missing values.

    rmse_vec   sqrt(mean |u_hat - u|^2)           vector RMSE (m/s)
    rmse_uv    sqrt(mean of the component errors^2 / 2)
    mae_uv     mean |component error|
    bias_speed mean(|u_hat| - |u|)
    corr_speed Pearson correlation of the speeds
    rmse_high  vector RMSE where the reference speed >= high_wind
"""
from __future__ import annotations

import math

import torch


class Scores:
    def __init__(self, high_wind: float = 10.8):
        self.hw = high_wind
        self.s = dict.fromkeys(["n", "se", "ae", "db", "sp", "so", "spp", "soo", "spo", "nh", "seh"], 0.0)

    @torch.no_grad()
    def update(self, pred: torch.Tensor, ref: torch.Tensor):
        p, r = pred.detach().float().movedim(1, -1).reshape(-1, 2), ref.detach().float().movedim(1, -1).reshape(-1, 2)
        ok = torch.isfinite(r).all(-1) & torch.isfinite(p).all(-1)
        p, r = p[ok], r[ok]
        if len(p) == 0:
            return
        e2 = ((p - r) ** 2).sum(-1)
        sp, so = p.norm(dim=-1), r.norm(dim=-1)
        hi = so >= self.hw
        s = self.s
        s["n"] += len(p)
        s["se"] += e2.sum().item()
        s["ae"] += (p - r).abs().sum().item()
        s["db"] += (sp - so).sum().item()
        s["sp"] += sp.sum().item()
        s["so"] += so.sum().item()
        s["spp"] += (sp * sp).sum().item()
        s["soo"] += (so * so).sum().item()
        s["spo"] += (sp * so).sum().item()
        s["nh"] += hi.sum().item()
        s["seh"] += e2[hi].sum().item()

    def result(self) -> dict:
        s, n = self.s, self.s["n"]
        if n == 0:
            return {"n": 0}
        cov = s["spo"] / n - s["sp"] / n * s["so"] / n
        vp, vo = s["spp"] / n - (s["sp"] / n) ** 2, s["soo"] / n - (s["so"] / n) ** 2
        return {"n": int(n), "rmse_vec": math.sqrt(s["se"] / n), "rmse_uv": math.sqrt(s["se"] / (2 * n)),
                "mae_uv": s["ae"] / (2 * n), "bias_speed": s["db"] / n,
                "corr_speed": cov / math.sqrt(max(vp * vo, 1e-12)),
                "rmse_high": math.sqrt(s["seh"] / s["nh"]) if s["nh"] else float("nan"), "n_high": int(s["nh"])}
