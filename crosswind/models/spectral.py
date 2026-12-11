"""Band-limited spectral representation of fields on the domain: the core of CROP lifting and
projection (Gao et al., "Discretization-invariance? On the Discretization Mismatch Errors in
Neural Operators").

A field f on a Grid is turned into the coefficients of a truncated Fourier series of a
periodic extension of the domain:

    f(x, y) ~ Re sum_{ky, kx} c_kx F[ky, kx] exp(2 pi i (kx (x - x0) / Px + ky (y - y0) / Py))

with kx = 0 .. mx - 1 (c_0 = 1, c_kx = 2 otherwise; f is real) and ky = -my .. my - 1.
Extensions (the domain is not periodic):
    mirror   even reflection about each far edge, period 2L (no jump at the edges; default)
    zero     zero padding to 2L
    periodic none, period L
Coefficients are normalised ("forward" FFT) and phase-corrected for the cell-centre samples,
so a band-limited field gives the same coefficients from any grid that resolves its modes:
this is what makes lifting from, and projecting to, different resolutions consistent. A grid
that resolves fewer modes than requested leaves the missing ones at zero.

Synthesis evaluates the series at the cell centres of any Grid inside the domain (separable,
two small matrix products) or at scattered points, so the decoder can output any resolution,
any window, or the stations directly.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from crosswind.grid import Grid


def _period(grid: Grid, extension: str) -> tuple[float, float]:
    f = 1.0 if extension == "periodic" else 2.0
    return f * grid.Ly, f * grid.Lx


def _freqs(my: int, mx: int, device) -> tuple[torch.Tensor, torch.Tensor]:
    ky = torch.cat([torch.arange(my), torch.arange(-my, 0)]).to(device, torch.float32)
    kx = torch.arange(mx, device=device, dtype=torch.float32)
    return ky, kx


def analyze(x: torch.Tensor, grid: Grid, modes: tuple[int, int], extension: str = "mirror") -> torch.Tensor:
    """x (B, C, ny, nx) on grid -> coefficients (B, C, 2 my, mx), complex64."""
    my, mx = modes
    assert x.shape[-2:] == grid.shape, (x.shape, grid.shape)
    with torch.autocast(x.device.type, enabled=False):
        x = x.float()
        if extension == "mirror":
            x = torch.cat([x, x.flip(-1)], -1)
            x = torch.cat([x, x.flip(-2)], -2)
        elif extension == "zero":
            x = nn.functional.pad(x, (0, x.shape[-1], 0, x.shape[-2]))
        elif extension != "periodic":
            raise ValueError(extension)
        Ny, Nx = x.shape[-2:]
        xf = torch.fft.rfft2(x, norm="forward")
        out = x.new_zeros(x.shape[:2] + (2 * my, mx), dtype=torch.complex64)
        ay, ax = min(my, (Ny - 1) // 2), min(mx, (Nx - 1) // 2)   # modes this grid resolves (no Nyquist)
        out[..., :ay, :ax] = xf[..., :ay, :ax]
        out[..., 2 * my - ay:, :ax] = xf[..., Ny - ay:, :ax]
        # samples sit at cell centres (j + 0.5) / N of the period: move the phase origin to the edge
        ky, kx = _freqs(my, mx, x.device)
        ph = torch.exp(-1j * math.pi * (ky[:, None] / Ny + kx[None, :] / Nx))
        return out * ph


def synthesize(coef: torch.Tensor, grid: Grid, query: "Grid | torch.Tensor", extension: str = "mirror",
               chunk: int = 65536) -> torch.Tensor:
    """Coefficients (B, C, 2 my, mx) from analyze on (the rectangle of) grid, evaluated at
    query: a Grid inside the rectangle -> (B, C, qny, qnx); points (P, 2) km -> (B, C, P)."""
    my, mx = coef.shape[-2] // 2, coef.shape[-1]
    Py, Px = _period(grid, extension)
    dev = coef.device
    ky, kx = _freqs(my, mx, dev)
    cx = torch.full((mx,), 2.0, device=dev)
    cx[0] = 1.0
    with torch.autocast(dev.type, enabled=False):
        if isinstance(query, Grid):
            u = torch.tensor((query.x - grid.x0) / Px, dtype=torch.float32, device=dev)
            v = torch.tensor((query.y - grid.y0) / Py, dtype=torch.float32, device=dev)
            Ex = cx * torch.exp(2j * math.pi * u[:, None] * kx[None])            # (qnx, mx)
            Ey = torch.exp(2j * math.pi * v[:, None] * ky[None])                 # (qny, 2my)
            t = torch.einsum("bokl,il->boki", coef, Ex.to(coef.dtype))
            return torch.einsum("jk,boki->boji", Ey.to(coef.dtype), t).real
        q = query.to(dev, torch.float32)
        out = []
        for p0 in range(0, len(q), chunk):
            u = (q[p0:p0 + chunk, 0] - grid.x0) / Px
            v = (q[p0:p0 + chunk, 1] - grid.y0) / Py
            E = (torch.exp(2j * math.pi * v[:, None, None] * ky[None, :, None])
                 * (cx * torch.exp(2j * math.pi * u[:, None] * kx[None]))[:, None, :])   # (p, 2my, mx)
            out.append(torch.einsum("bokl,pkl->bop", coef, E.to(coef.dtype)).real)
        return torch.cat(out, -1)


class SpectralWeights(nn.Module):
    """Learned complex weights per retained mode.
    full:      out[o, k] = sum_i in[i, k] W[i, o, k]      (cin x cout x modes)
    depthwise: out[c, k] = in[c, k] W[c, k]               (cin x modes, cout = cin); channel mixing
               is left to a pointwise layer after synthesis (it commutes with it)."""

    def __init__(self, cin: int, cout: int, modes: tuple[int, int], factorization: str = "full"):
        super().__init__()
        my, mx = modes
        self.factorization = factorization
        if factorization == "full":
            scale = 1.0 / (cin * cout)
            self.w = nn.Parameter(scale * torch.randn(cin, cout, 2 * my, mx, dtype=torch.cfloat))
        elif factorization == "depthwise":
            assert cin == cout, "depthwise spectral weights keep the channel count"
            self.w = nn.Parameter(torch.ones(cin, 2 * my, mx, dtype=torch.cfloat)
                                  + 0.02 * torch.randn(cin, 2 * my, mx, dtype=torch.cfloat))
        else:
            raise ValueError(factorization)

    def forward(self, c: torch.Tensor) -> torch.Tensor:
        if self.factorization == "full":
            return torch.einsum("bikl,iokl->bokl", c, self.w)
        return c * self.w
