"""WindCast v2 (CrossWind): regional-only, terrain-conditioned cross-resolution downscaling.

    x  (MEPS + AROME-Arctic, 4 fields each, any grid of the domain)
      -> lifting (crop | linear)            -> z on the fixed latent grid
    terrain + time -> AuxEncoder            -> a on the latent grid
      -> fusion(z, a)                       (concat | add | gating | attention)
      -> backbone                           (identity | resnet | unet | fno | ufno | uno)
      -> decoder(query)                     (crop | interp | gno) at any Grid / points
      -> pointwise head [+ per-query extras] -> u10, v10 (normalised; direct or residual)

Per-query extras (head.extras, optional, not in the initial baseline): the input mean wind
and / or the terrain descriptors at the query resolution, concatenated to the decoded
features before the head. They are the only path for detail finer than the retained modes.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from crosswind.grid import DOMAIN, Grid
from crosswind.models.aux_encoder import AuxEncoder
from crosswind.models.backbones import build_backbone
from crosswind.models.decoders import build_decoder
from crosswind.models.fusion import build_fusion
from crosswind.models.lifting import build_lifting


class PointwiseHead(nn.Module):
    def __init__(self, cin, cout=2, hidden=64, layers=2):
        super().__init__()
        mods, c = [], cin
        for _ in range(layers):
            mods += [nn.Linear(c, hidden), nn.GELU()]
            c = hidden
        mods.append(nn.Linear(c, cout))
        self.net = nn.Sequential(*mods)

    def forward(self, h):                       # (B, C, ...) -> (B, cout, ...)
        return self.net(h.movedim(1, -1)).movedim(-1, 1)


def latent_grid(cfg: dict) -> Grid:
    lat = cfg["latent"]
    if "res_km" in lat:
        return DOMAIN.near_resolution(lat["res_km"])        # latent cells need not divide the extent
    return DOMAIN.with_shape(lat["ny"], lat["nx"])


class CrossWind(nn.Module):
    def __init__(self, cfg: dict, n_in: int, n_terrain: int, n_time: int = 5, n_extra: int = 0, n_out: int = 2):
        super().__init__()
        self.cfg = cfg
        self.latent = latent_grid(cfg)
        C = cfg["width"]
        L = dict(cfg["lifting"])
        self.lift = build_lifting(L.pop("kind"), n_in, C, self.latent, **L)
        A = dict(cfg["aux"])
        Ca = A.pop("channels")
        self.aux = AuxEncoder(n_terrain, n_time, Ca, self.latent, lifting=A.pop("lifting"), **A)
        Fu = dict(cfg["fusion"])
        self.fusion = build_fusion(Fu.pop("kind"), C, Ca, **Fu)
        Bb = dict(cfg["backbone"])
        self.backbone = build_backbone(Bb.pop("name"), C, **Bb)
        D = dict(cfg["decoder"])
        Cd = D.pop("channels", C)
        self.decoder = build_decoder(D.pop("kind"), C, Cd, **D)
        H = cfg["head"]
        self.head = PointwiseHead(Cd + n_extra, n_out, H.get("hidden", 64), H.get("layers", 2))
        if cfg.get("zero_init_head", False):
            nn.init.zeros_(self.head.net[-1].weight)
            nn.init.zeros_(self.head.net[-1].bias)

    def encode(self, x, x_grid: Grid, tfeat, terrain=None, terrain_grid=None):
        """Everything up to the latent field after the backbone (B, C, *latent.shape)."""
        z = self.lift(x, x_grid)
        a = self.aux(terrain, terrain_grid, tfeat)
        return self.backbone(self.fusion(z, a))

    def decode(self, z, query, extras=None):
        h = self.decoder(z, self.latent, query)
        if extras is not None:
            h = torch.cat([h, extras.to(h.dtype)], 1)
        return self.head(h)

    def forward(self, x, x_grid: Grid, tfeat, query, terrain=None, terrain_grid=None, extras=None):
        return self.decode(self.encode(x, x_grid, tfeat, terrain, terrain_grid), query, extras)


def count_parameters(model: nn.Module) -> int:
    """Real parameters (a complex weight counts twice)."""
    return sum(p.numel() * (2 if p.is_complex() else 1) for p in model.parameters() if p.requires_grad)
