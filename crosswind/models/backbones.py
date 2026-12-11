"""Stages 4-5: the intermediate spatial network on the fixed latent grid, (B, C, H, W) ->
(B, C, H, W). Every network sees the same latent grid whatever the input / output
resolution, so it never has to be discretization-invariant itself (the CROP argument).

    identity  no intermediate network (lifting -> fusion -> projection)
    resnet    residual 3x3 conv blocks
    unet      U-Net (strided downsampling, transposed-conv upsampling, skips)
    fno       Fourier layers (spectral conv + 1x1), zero-padded against the non-periodic edges
    ufno      FNO whose last `unet_layers` layers get a parallel U-Net branch (Wen et al. 2022)
    uno       U-shaped neural operator: spectral convs that halve / double the grid, with skips

Common options: width (= the latent channels), depth (layers / blocks / levels), residual
(add the input to the output: z + net(z)).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _norm(c):
    return nn.GroupNorm(min(8, c), c)


class Identity(nn.Module):
    def __init__(self, width, **_):
        super().__init__()

    def forward(self, x):
        return x


class ResBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(c, c, 3, padding=1), _norm(c), nn.GELU(),
                                 nn.Conv2d(c, c, 3, padding=1), _norm(c))

    def forward(self, x):
        return F.gelu(x + self.net(x))


class ResNet(nn.Module):
    def __init__(self, width, depth=4, **_):
        super().__init__()
        self.blocks = nn.Sequential(*[ResBlock(width) for _ in range(depth)])

    def forward(self, x):
        return self.blocks(x)


class UNet(nn.Module):
    def __init__(self, width, depth=3, base=None, cin=None, cout=None, **_):
        super().__init__()
        cin, cout, b = cin or width, cout or width, base or width
        chans = [b * 2 ** i for i in range(depth + 1)]
        self.inc = nn.Sequential(nn.Conv2d(cin, chans[0], 3, padding=1), _norm(chans[0]), nn.GELU())
        self.down = nn.ModuleList(nn.Sequential(nn.Conv2d(chans[i], chans[i + 1], 3, stride=2, padding=1),
                                                _norm(chans[i + 1]), nn.GELU(), ResBlock(chans[i + 1]))
                                  for i in range(depth))
        self.up = nn.ModuleList(nn.ConvTranspose2d(chans[i + 1], chans[i], 2, stride=2) for i in reversed(range(depth)))
        self.merge = nn.ModuleList(nn.Sequential(nn.Conv2d(2 * chans[i], chans[i], 3, padding=1), _norm(chans[i]),
                                                 nn.GELU()) for i in reversed(range(depth)))
        self.out = nn.Conv2d(chans[0], cout, 1)

    def forward(self, x):
        h = [self.inc(x)]
        for d in self.down:
            h.append(d(h[-1]))
        y = h.pop()
        for up, merge in zip(self.up, self.merge):
            s = h.pop()
            y = up(y)
            y = F.pad(y, (0, s.shape[-1] - y.shape[-1], 0, s.shape[-2] - y.shape[-2]))
            y = merge(torch.cat([y, s], 1))
        return self.out(y)


class SpectralConv2d(nn.Module):
    """FNO spectral convolution on a fixed grid; out_size resamples (UNO)."""

    def __init__(self, cin, cout, modes):
        super().__init__()
        self.my, self.mx = modes
        scale = 1.0 / (cin * cout)
        self.w = nn.Parameter(scale * torch.randn(cin, cout, 2 * self.my, self.mx, dtype=torch.cfloat))

    def forward(self, x, out_size=None):
        H, W = x.shape[-2:]
        Ho, Wo = out_size or (H, W)
        with torch.autocast(x.device.type, enabled=False):
            xf = torch.fft.rfft2(x.float(), norm="forward")
            my = min(self.my, H // 2, Ho // 2)
            mx = min(self.mx, W // 2 + 1, Wo // 2 + 1)
            out = torch.zeros(x.shape[0], self.w.shape[1], Ho, Wo // 2 + 1, dtype=torch.cfloat, device=x.device)
            out[:, :, :my, :mx] = torch.einsum("bixy,ioxy->boxy", xf[:, :, :my, :mx], self.w[:, :, :my, :mx])
            out[:, :, -my:, :mx] = torch.einsum("bixy,ioxy->boxy", xf[:, :, -my:, :mx], self.w[:, :, -my:, :mx])
            return torch.fft.irfft2(out, s=(Ho, Wo), norm="forward")


class FNO(nn.Module):
    def __init__(self, width, depth=4, modes=(24, 24), pad=8, unet_layers=0, **_):
        super().__init__()
        self.pad = pad
        self.spectral = nn.ModuleList(SpectralConv2d(width, width, modes) for _ in range(depth))
        self.pointwise = nn.ModuleList(nn.Conv2d(width, width, 1) for _ in range(depth))
        self.first_unet = depth - unet_layers
        self.unets = nn.ModuleList(UNet(width, depth=3, base=max(8, width // 2)) for _ in range(unet_layers))

    def forward(self, x):
        H, W = x.shape[-2:]
        h = F.pad(x, (0, self.pad, 0, self.pad))
        n = len(self.spectral)
        for i in range(n):
            y = self.spectral[i](h) + self.pointwise[i](h)
            if i >= self.first_unet:
                y = y + self.unets[i - self.first_unet](h)
            h = F.gelu(y) if i < n - 1 else y
        return h[..., :H, :W]


class UFNO(FNO):
    def __init__(self, width, depth=4, modes=(24, 24), pad=8, unet_layers=2, **kw):
        super().__init__(width, depth, modes, pad, unet_layers)


class UNOBlock(nn.Module):
    def __init__(self, cin, cout, modes):
        super().__init__()
        self.spec = SpectralConv2d(cin, cout, modes)
        self.point = nn.Conv2d(cin, cout, 1)
        self.norm = _norm(cout)

    def forward(self, x, size):
        skip = F.interpolate(self.point(x), size=size, mode="bilinear", align_corners=False)
        return F.gelu(self.norm(self.spec(x, size) + skip))


class UNO(nn.Module):
    """Levels: width * mult at grid / 2^level; modes halve with the grid."""

    def __init__(self, width, depth=3, modes=(24, 24), pad=8, **_):
        super().__init__()
        self.pad, self.depth = pad, depth
        ch = [width * min(2 ** i, 4) for i in range(depth + 1)]
        md = [(max(2, modes[0] // 2 ** i), max(2, modes[1] // 2 ** i)) for i in range(depth + 1)]
        self.enc = nn.ModuleList(UNOBlock(ch[i], ch[i + 1], md[i + 1]) for i in range(depth))
        self.mid = UNOBlock(ch[depth], ch[depth], md[depth])
        self.dec = nn.ModuleList(UNOBlock(2 * ch[i + 1], ch[i], md[i]) for i in reversed(range(depth)))
        self.out = nn.Conv2d(2 * ch[0], width, 1)

    def forward(self, x):
        H, W = x.shape[-2:]
        h = F.pad(x, (0, self.pad, 0, self.pad))
        sizes = [h.shape[-2:]]
        for _ in range(self.depth):
            s = sizes[-1]
            sizes.append(((s[0] + 1) // 2, (s[1] + 1) // 2))
        skips = [h]
        for i, blk in enumerate(self.enc):
            skips.append(blk(skips[-1], sizes[i + 1]))
        y = self.mid(skips[-1], sizes[-1])
        for j, blk in enumerate(self.dec):
            lvl = self.depth - j
            y = blk(torch.cat([y, skips[lvl]], 1), sizes[lvl - 1])
        y = self.out(torch.cat([y, skips[0]], 1))
        return y[..., :H, :W]


BACKBONES = {"identity": Identity, "resnet": ResNet, "unet": UNet, "fno": FNO, "ufno": UFNO, "uno": UNO}


class Residual(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        return x + self.net(x)


def build_backbone(name: str, width: int, residual: bool = False, **kw) -> nn.Module:
    net = BACKBONES[name](width, **kw)
    return Residual(net) if residual and name != "identity" else net
