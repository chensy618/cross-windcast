"""Stage 1: lifting the regional forecasts (any grid of the domain) onto the fixed latent grid.

    crop    band-limited spectral lifting: FFT on the input grid -> learned weights on the
            retained modes -> evaluation on the latent grid (resolution-consistent by design)
    linear  resample the input to the latent grid (antialiased bilinear) -> pointwise MLP
            (the control: what most CNN downscalers do)
"""
from __future__ import annotations

import torch
import torch.nn as nn

from crosswind.grid import Grid, sample
from crosswind.models.spectral import SpectralWeights, analyze, synthesize


class CROPLifting(nn.Module):
    def __init__(self, cin: int, cout: int, latent: Grid, modes=(48, 48), extension="mirror",
                 factorization="full"):
        super().__init__()
        self.latent, self.modes, self.extension = latent, tuple(modes), extension
        self.weights = SpectralWeights(cin, cout, self.modes, factorization)
        self.bias = nn.Parameter(torch.zeros(1, cout if factorization == "full" else cin, 1, 1))
        self.mix = nn.Identity() if factorization == "full" else nn.Conv2d(cin, cout, 1)

    def forward(self, x: torch.Tensor, grid: Grid) -> torch.Tensor:
        assert grid.key()[:4] == self.latent.key()[:4], "the input grid must cover the latent rectangle"
        c = self.weights(analyze(x, grid, self.modes, self.extension))
        return self.mix(synthesize(c, grid, self.latent, self.extension) + self.bias)


class LinearLifting(nn.Module):
    def __init__(self, cin: int, cout: int, latent: Grid, hidden: int | None = None, **_):
        super().__init__()
        self.latent = latent
        h = hidden or 2 * cout
        self.net = nn.Sequential(nn.Conv2d(cin, h, 1), nn.GELU(), nn.Conv2d(h, cout, 1))

    def forward(self, x: torch.Tensor, grid: Grid) -> torch.Tensor:
        return self.net(sample(x, grid, self.latent))


def build_lifting(kind: str, cin: int, cout: int, latent: Grid, **kw) -> nn.Module:
    if kind == "crop":
        return CROPLifting(cin, cout, latent, **kw)
    if kind == "linear":
        return LinearLifting(cin, cout, latent, **{k: v for k, v in kw.items() if k == "hidden"})
    raise ValueError(f"unknown lifting {kind!r}")
