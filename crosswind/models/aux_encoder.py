"""Auxiliary encoder: terrain descriptors (static, on their own grid of the domain) and the
time features of the valid time -> (B, Ca, H, W) on the latent grid.

Terrain encoders (model.aux.encoder):
    cnn     convolutional encoder on the terrain grid (default): 3x3 conv blocks with two
            stride-2 downsamplings, then area pooling to the latent grid. Keeps sub-latent-cell
            terrain statistics (ridges, valleys, coast) instead of truncating them to the
            retained Fourier modes. The terrain is fixed at 1 km, so it needs no
            resolution invariance.
    linear  area mean to the latent grid + pointwise MLP
    crop    CROP spectral lifting (as the forecasts)
Time features (lead / 66, hour and day-of-year sin / cos) are embedded by an MLP and added
to every latent cell.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from crosswind.grid import Grid
from crosswind.models.lifting import build_lifting


class TerrainCNN(nn.Module):
    def __init__(self, cin: int, cout: int, latent: Grid, hidden: int = 32, **_):
        super().__init__()
        self.latent = latent
        gn = lambda c: nn.GroupNorm(min(8, c), c)  # noqa: E731
        self.net = nn.Sequential(
            nn.Conv2d(cin, hidden, 3, padding=1), gn(hidden), nn.GELU(),
            nn.Conv2d(hidden, hidden, 3, stride=2, padding=1), gn(hidden), nn.GELU(),
            nn.Conv2d(hidden, hidden, 3, padding=1), gn(hidden), nn.GELU(),
            nn.Conv2d(hidden, hidden, 3, stride=2, padding=1), gn(hidden), nn.GELU(),
            nn.Conv2d(hidden, cout, 1))

    def forward(self, t: torch.Tensor, grid: Grid) -> torch.Tensor:
        assert grid.key()[:4] == self.latent.key()[:4], "the terrain grid must cover the latent rectangle"
        return F.adaptive_avg_pool2d(self.net(t), self.latent.shape)


class AuxEncoder(nn.Module):
    def __init__(self, n_terrain: int, n_time: int, cout: int, latent: Grid, encoder="cnn", **kw):
        super().__init__()
        self.n_terrain = n_terrain
        if n_terrain:
            if encoder == "cnn":
                self.terrain = TerrainCNN(n_terrain, cout, latent, **kw)
            else:
                self.terrain = build_lifting(encoder, n_terrain, cout, latent,
                                             **{k: v for k, v in kw.items() if k != "hidden" or encoder == "linear"})
        self.time = nn.Sequential(nn.Linear(n_time, cout), nn.GELU(), nn.Linear(cout, cout))
        self.out = nn.Sequential(nn.GELU(), nn.Conv2d(cout, cout, 1))
        self.latent = latent

    def forward(self, terrain: torch.Tensor | None, terrain_grid: Grid | None, tfeat: torch.Tensor):
        B = tfeat.shape[0]
        h = self.time(tfeat)[:, :, None, None]
        if self.n_terrain:
            # terrain is static: encode it once (batch 1) and broadcast
            t = terrain if terrain.dim() == 4 else terrain[None]
            h = h + self.terrain(t[:1], terrain_grid).expand(B, -1, -1, -1)
        else:
            h = h.expand(-1, -1, *self.latent.shape)
        return self.out(h)
