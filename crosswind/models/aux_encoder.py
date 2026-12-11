"""Auxiliary encoder: terrain descriptors (on their own grid of the domain) and the time
features of the valid time -> (B, Ca, H, W) on the latent grid.

The terrain is lifted with the same machinery as the forecasts (crop or linear), so it is
aligned to the latent grid at any terrain resolution; time features (lead / 66, hour and
day-of-year sin / cos) are embedded by an MLP and added to every latent cell.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from crosswind.grid import Grid
from crosswind.models.lifting import build_lifting


class AuxEncoder(nn.Module):
    def __init__(self, n_terrain: int, n_time: int, cout: int, latent: Grid, lifting="crop", **lift_kw):
        super().__init__()
        self.n_terrain = n_terrain
        if n_terrain:
            self.terrain = build_lifting(lifting, n_terrain, cout, latent, **lift_kw)
        self.time = nn.Sequential(nn.Linear(n_time, cout), nn.GELU(), nn.Linear(cout, cout))
        self.out = nn.Sequential(nn.GELU(), nn.Conv2d(cout, cout, 1))
        self.latent = latent

    def forward(self, terrain: torch.Tensor | None, terrain_grid: Grid | None, tfeat: torch.Tensor):
        B = tfeat.shape[0]
        h = self.time(tfeat)[:, :, None, None]
        if self.n_terrain:
            # terrain is static: lift it once (batch 1) and broadcast
            t = terrain if terrain.dim() == 4 else terrain[None]
            h = h + self.terrain(t[:1], terrain_grid).expand(B, -1, -1, -1)
        else:
            h = h.expand(-1, -1, *self.latent.shape)
        return self.out(h)
