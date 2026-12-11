"""CROP primitives: a band-limited field gives the same coefficients and the same values from
any resolution of the domain, and at windows / scattered points."""
import math

import pytest
import torch

from crosswind.grid import DOMAIN, sample
from crosswind.models.decoders import CROPProjection
from crosswind.models.lifting import CROPLifting
from crosswind.models.spectral import analyze, synthesize


def field(g, xy=None):
    if xy is None:
        X = torch.tensor(g.x, dtype=torch.float32)[None]
        Y = torch.tensor(g.y, dtype=torch.float32)[:, None]
    else:
        X, Y = xy[:, 0], xy[:, 1]
    u, v = (X - DOMAIN.x0) / (2 * DOMAIN.Lx), (Y - DOMAIN.y0) / (2 * DOMAIN.Ly)
    f = (torch.cos(2 * math.pi * 3 * u) * torch.cos(2 * math.pi * 5 * v) + 0.5 * torch.cos(2 * math.pi * 11 * u)
         + 0.3 * torch.cos(2 * math.pi * 7 * v) * torch.cos(2 * math.pi * 2 * u))
    return f[None, None] if xy is None else f[None, None]


@pytest.mark.parametrize("res", [5.0, 2.5, 1.0, 0.5])
def test_coefficients_resolution_consistent(res):
    ref = analyze(field(DOMAIN.at_resolution(5.0)), DOMAIN.at_resolution(5.0), (16, 16))
    g = DOMAIN.at_resolution(res)
    c = analyze(field(g), g, (16, 16))
    assert (c - ref).abs().max() < 1e-5


def test_synthesis_grid_window_points():
    g = DOMAIN.at_resolution(2.5)
    c = analyze(field(g), g, (16, 16))
    q = DOMAIN.at_resolution(1.0)
    assert (synthesize(c, g, q) - field(q)).abs().max() < 1e-4
    w = DOMAIN.at_resolution(0.5).window(-100, 130, 50, 40)
    assert (synthesize(c, g, w) - field(w)).abs().max() < 1e-4
    pts = torch.tensor([[0.0, 0.0], [100.0, -50.0], [-300.0, 200.0]])
    assert (synthesize(c, g, pts) - field(None, pts)).abs().max() < 1e-4


def test_coarse_grid_leaves_unresolved_modes_zero():
    g = DOMAIN.near_resolution(10.0)        # 86 x 74 cells -> mirror period resolves < 86 / 74 modes
    c = analyze(torch.randn(1, 1, *g.shape), g, (128, 128))
    assert c[..., 86:].abs().max() == 0


def test_crop_lifting_and_projection_consistent_across_resolutions():
    torch.manual_seed(0)
    latent = DOMAIN.near_resolution(10.0)
    lift = CROPLifting(1, 4, latent, modes=(12, 12))
    zs = [lift(field(DOMAIN.at_resolution(r)), DOMAIN.at_resolution(r)) for r in (5.0, 2.5, 1.0)]
    assert all((z - zs[0]).abs().max() < 1e-4 for z in zs)
    proj = CROPProjection(4, 2, modes=(12, 12))
    p1 = proj(zs[0], latent, DOMAIN.at_resolution(1.0))
    p05 = proj(zs[0], latent, DOMAIN.at_resolution(0.5))
    # restriction of the 0.5 km output to 1 km equals the 1 km output up to the averaging error
    assert (sample(p05, DOMAIN.at_resolution(0.5), DOMAIN.at_resolution(1.0)) - p1).abs().max() < 1e-2


def test_grid_resolutions_divide_domain():
    for r in (5.0, 2.5, 1.0, 0.5, 0.1):
        g = DOMAIN.at_resolution(r)
        assert abs(g.dx - r) < 1e-9 and abs(g.dy - r) < 1e-9
    assert DOMAIN.shape == (298, 344)


def test_window_sampling_is_area_mean_like_full_domain():
    g1 = DOMAIN.at_resolution(1.0)
    f = torch.randn(1, 3, *g1.shape)
    full5 = sample(f, g1, DOMAIN.at_resolution(5.0))
    w5 = DOMAIN.at_resolution(5.0).window(-100, 130, 100, 100)
    i0, j0 = round((w5.x0 - DOMAIN.x0) / 5), round((w5.y0 - DOMAIN.y0) / 5)
    assert torch.allclose(sample(f, g1, w5), full5[..., j0:j0 + w5.ny, i0:i0 + w5.nx], atol=1e-5)
