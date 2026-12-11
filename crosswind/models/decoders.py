"""Stage 6: projection / decoding from the latent grid to the requested output, which is
either a Grid (any resolution or window inside the domain) or scattered points (P, 2) km,
e.g. the stations. Output (B, C, qny, qnx) or (B, C, P).

    crop    band-limited spectral projection: FFT of the latent field -> learned weights on
            the retained modes -> evaluation at the query (CROP)
    interp  1x1 conv on the latent grid, then bilinear interpolation at the query
    gno     graph neural operator: kernel integral over the latent cells within radius r of
            each query point, k((y - x) / r, |y - x| / r, z(y)) * z(y), averaged (as WindCast v1)
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from scipy.spatial import cKDTree

from crosswind.grid import Grid, query_points, sample
from crosswind.models.spectral import SpectralWeights, analyze, synthesize


def _out_shape(x: torch.Tensor, query) -> torch.Tensor:
    if isinstance(query, Grid):
        return x.reshape(x.shape[0], x.shape[1], query.ny, query.nx)
    return x


class CROPProjection(nn.Module):
    def __init__(self, cin, cout, modes=(48, 48), extension="mirror", factorization="depthwise", **_):
        super().__init__()
        self.modes, self.extension = tuple(modes), extension
        self.weights = SpectralWeights(cin, cin if factorization == "depthwise" else cout, self.modes, factorization)
        c_mid = cin if factorization == "depthwise" else cout
        self.bias = nn.Parameter(torch.zeros(c_mid))
        self.mix = nn.Linear(c_mid, cout) if factorization == "depthwise" else nn.Identity()

    def forward(self, z, latent: Grid, query):
        c = self.weights(analyze(z, latent, self.modes, self.extension))
        y = synthesize(c, latent, query, self.extension)                       # (B, C, ...)
        y = y.movedim(1, -1) + self.bias
        return self.mix(y).movedim(-1, 1)


class InterpDecoder(nn.Module):
    def __init__(self, cin, cout, **_):
        super().__init__()
        self.proj = nn.Conv2d(cin, cout, 1)

    def forward(self, z, latent: Grid, query):
        return sample(self.proj(z), latent, query, antialias=False)


class GNODecoder(nn.Module):
    def __init__(self, cin, cout, radius_km=12.0, hidden=64, chunk=65536, **_):
        super().__init__()
        self.r, self.chunk = radius_km, chunk
        self.kernel = nn.Sequential(nn.Linear(3 + cin, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(),
                                    nn.Linear(hidden, cin))
        self.proj = nn.Linear(cin, cout)
        self._cache: dict = {}

    def _neighbours(self, latent: Grid, q: np.ndarray, key):
        if key in self._cache:
            return self._cache[key]
        src = latent.points()
        nb = cKDTree(src).query_ball_point(q, self.r)
        cnt = np.array([len(a) for a in nb])
        if cnt.min() == 0:
            raise ValueError(f"{(cnt == 0).sum()} query points without latent cells within {self.r} km")
        K = int(cnt.max())
        idx = np.zeros((len(q), K), np.int64)
        mask = np.zeros((len(q), K), np.float32)
        for p, a in enumerate(nb):
            idx[p, :len(a)], mask[p, :len(a)] = a, 1.0
        rel = (src[idx] - q[:, None]) / self.r
        out = (torch.from_numpy(idx), torch.from_numpy(mask), torch.from_numpy(rel.astype(np.float32)))
        if len(self._cache) > 8:
            self._cache.clear()
        self._cache[key] = out
        return out

    def forward(self, z, latent: Grid, query):
        dev = z.device
        if isinstance(query, Grid):
            q, key = query.points(), (latent.key(), query.key())
        else:
            q = query.detach().cpu().numpy().astype(np.float64)
            key = (latent.key(), hash(q.tobytes()))
        idx, mask, rel = self._neighbours(latent, q, key)
        f = z.flatten(2).transpose(1, 2)                                      # (B, n, C)
        outs = []
        for p0 in range(0, len(q), self.chunk):
            i = idx[p0:p0 + self.chunk].to(dev)
            m = mask[p0:p0 + self.chunk].to(dev)[None, :, :, None]
            r = rel[p0:p0 + self.chunk].to(dev)[None].expand(f.shape[0], -1, -1, -1)
            fy = f[:, i]                                                      # (B, p, K, C)
            k = self.kernel(torch.cat([r, r.norm(dim=-1, keepdim=True), fy], -1))
            outs.append(self.proj((k * fy * m).sum(2) / m.sum(2)))
        y = torch.cat(outs, 1).transpose(1, 2)                                # (B, C, P)
        return _out_shape(y, query)


DECODERS = {"crop": CROPProjection, "interp": InterpDecoder, "gno": GNODecoder}


def build_decoder(kind: str, cin: int, cout: int, **kw) -> nn.Module:
    return DECODERS[kind](cin, cout, **kw)
