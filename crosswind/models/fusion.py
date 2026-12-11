"""Stage 3: fusing the lifted forecast z (B, C, H, W) with the auxiliary terrain / time
features a (B, Ca, H, W) on the latent grid -> (B, C, H, W).

    concat     1x1 conv of [z, a]
    add        z + 1x1 conv(a)
    gating     g = sigmoid(1x1 conv [z, a]);  g * z + (1 - g) * 1x1 conv(a)
    attention  windowed cross-attention: z queries the auxiliary features of its w x w window
               (terrain context around each latent cell), residual + pointwise MLP
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConcatFusion(nn.Module):
    def __init__(self, c, ca, **_):
        super().__init__()
        self.proj = nn.Conv2d(c + ca, c, 1)

    def forward(self, z, a):
        return self.proj(torch.cat([z, a], 1))


class AddFusion(nn.Module):
    def __init__(self, c, ca, **_):
        super().__init__()
        self.proj = nn.Conv2d(ca, c, 1)

    def forward(self, z, a):
        return z + self.proj(a)


class GatingFusion(nn.Module):
    def __init__(self, c, ca, **_):
        super().__init__()
        self.gate = nn.Conv2d(c + ca, c, 1)
        self.proj = nn.Conv2d(ca, c, 1)

    def forward(self, z, a):
        g = torch.sigmoid(self.gate(torch.cat([z, a], 1)))
        return g * z + (1 - g) * self.proj(a)


class AttentionFusion(nn.Module):
    def __init__(self, c, ca, heads=4, window=8, **_):
        super().__init__()
        self.w = window
        self.kv = nn.Conv2d(ca, c, 1)
        self.nq, self.nkv = nn.LayerNorm(c), nn.LayerNorm(c)
        self.attn = nn.MultiheadAttention(c, heads, batch_first=True)
        self.mlp = nn.Sequential(nn.LayerNorm(c), nn.Linear(c, 2 * c), nn.GELU(), nn.Linear(2 * c, c))

    def _windows(self, x):                          # (B, C, H, W) -> (B * nw, w * w, C)
        B, C, H, W = x.shape
        w = self.w
        x = x.reshape(B, C, H // w, w, W // w, w).permute(0, 2, 4, 3, 5, 1)
        return x.reshape(-1, w * w, C)

    def forward(self, z, a):
        B, C, H, W = z.shape
        w = self.w
        ph, pw = (-H) % w, (-W) % w
        zp = F.pad(z, (0, pw, 0, ph))
        ap = F.pad(self.kv(a), (0, pw, 0, ph))
        q, kv = self._windows(zp), self._windows(ap)
        h = q + self.attn(self.nq(q), self.nkv(kv), self.nkv(kv), need_weights=False)[0]
        h = h + self.mlp(h)
        Hp, Wp = H + ph, W + pw
        h = h.reshape(B, Hp // w, Wp // w, w, w, C).permute(0, 5, 1, 3, 2, 4).reshape(B, C, Hp, Wp)
        return h[..., :H, :W]


FUSIONS = {"concat": ConcatFusion, "add": AddFusion, "gating": GatingFusion, "attention": AttentionFusion}


def build_fusion(kind: str, c: int, ca: int, **kw) -> nn.Module:
    return FUSIONS[kind](c, ca, **kw)
