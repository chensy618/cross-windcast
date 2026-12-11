"""Glue between a batch and the model: normalisation, per-query extras, the objective
(direct | residual) and the losses. Shared by training and evaluation.

Objective (stage 7):
    direct    head output = u / y_std
    residual  head output = (u - base) / y_std, base = MEPS / AROME-Arctic mean wind
              interpolated to the query
Supervision (stage 8): grid loss on MET Nordic (masked vector MSE); with
train.station_weight > 0 also the station loss at the stations of the training groups
(the decoder is queried at the station positions directly).
"""
from __future__ import annotations

import numpy as np
import torch

from crosswind.data.dataset import Sources
from crosswind.grid import DOMAIN, Grid, sample
from crosswind.models.model import CrossWind


def n_extra(cfg: dict, n_terrain: int) -> int:
    ex = cfg["model"]["head"].get("extras", [])
    return 2 * ("base" in ex) + n_terrain * ("terrain" in ex)


class Runner:
    def __init__(self, model: CrossWind, src: Sources, stats: dict, cfg: dict, device):
        self.model, self.src, self.cfg, self.device = model, src, cfg, device
        self.y_std = float(stats["y_std"])
        self.objective = cfg.get("objective", "direct")
        self.extras = cfg["model"]["head"].get("extras", [])
        T = src.terrain
        self.terrain = torch.from_numpy(T.fields)[None].to(device)
        self.terrain_grid: Grid = T.grid
        self.x_grid: Grid = DOMAIN
        st = src.stations
        self.st_xy = torch.from_numpy(st.xy).to(device)
        self.st_inside = torch.from_numpy(st.inside).to(device)
        hold = cfg["data"].get("holdout_groups", [])
        self.st_train = torch.from_numpy(st.inside & ~np.isin(st.groups, hold)).to(device)

    def to_device(self, batch: dict) -> dict:
        return {k: (v.to(self.device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}

    def base(self, uv, query):
        return sample(uv, self.x_grid, query) / self.y_std

    def query_extras(self, uv, query):
        parts = []
        if "base" in self.extras:
            parts.append(self.base(uv, query))
        if "terrain" in self.extras:
            t = sample(self.terrain, self.terrain_grid, query)
            parts.append(t.expand(uv.shape[0], *t.shape[1:]))
        return torch.cat(parts, 1) if parts else None

    def encode(self, b):
        return self.model.encode(b["x"], self.x_grid, b["tfeat"], self.terrain, self.terrain_grid)

    def decode(self, z, b, query):
        """Normalised wind (B, 2, ...) at query (what the loss compares)."""
        out = self.model.decode(z, query, self.query_extras(b["uv"], query))
        if self.objective == "residual":
            out = out + self.base(b["uv"], query)
        return out

    def predict(self, b, query, z=None):
        """Wind in m/s at query."""
        z = self.encode(b) if z is None else z
        return self.decode(z, b, query).float() * self.y_std

    def losses(self, b, target_grid: Grid):
        z = self.encode(b)
        pred = self.decode(z, b, target_grid).float()
        y = b["y"] / self.y_std
        ok = torch.isfinite(y).all(1, keepdim=True)
        grid_loss = (((pred - torch.nan_to_num(y)) ** 2).sum(1, keepdim=True) * ok).sum() / ok.sum().clamp(min=1)
        gw = self.cfg["train"].get("grid_weight", 1.0)
        out = {"grid": grid_loss, "loss": gw * grid_loss}
        w = self.cfg["train"].get("station_weight", 0.0)
        if w > 0:
            ps = self.decode(z, b, self.st_xy).float()                        # (B, 2, S)
            o = b["obs"].transpose(1, 2) / self.y_std
            m = (torch.isfinite(o).all(1) & self.st_train[None]).float()[:, None]
            st_loss = (((ps - torch.nan_to_num(o)) ** 2) * m).sum() / m.sum().clamp(min=1)
            out["station"] = st_loss
            out["loss"] = gw * grid_loss + w * st_loss
        return out, pred
