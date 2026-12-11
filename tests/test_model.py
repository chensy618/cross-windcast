"""Every component variant builds, runs forward / backward, and decodes at any resolution,
window and at points."""
import copy
from pathlib import Path

import pytest
import torch

from crosswind.config import load_config
from crosswind.grid import DOMAIN
from crosswind.models.model import CrossWind, count_parameters

CFG = load_config(Path(__file__).resolve().parents[1] / "configs" / "base.yaml")["model"]


def small(**over):
    c = copy.deepcopy(CFG)
    c["latent"] = {"res_km": 20.0}                   # 37 x 43 latent cells (near_resolution)
    c["width"] = 8
    c["lifting"]["modes"] = [8, 8]
    c["aux"].update(channels=4, hidden=8)
    c["decoder"].update(channels=8, modes=[8, 8])
    c["backbone"] = {"name": "resnet", "depth": 1}
    c["head"] = {"hidden": 8, "layers": 1, "extras": []}
    for k, v in over.items():
        d = c
        *h, last = k.split(".")
        for kk in h:
            d = d[kk]
        d[last] = v
    return c


def run(cfg, query=None, n_extra=0):
    torch.manual_seed(0)
    m = CrossWind(cfg, n_in=8, n_terrain=3, n_extra=n_extra)
    xg, tg = DOMAIN, DOMAIN.at_resolution(5.0)
    x = torch.randn(2, 8, *xg.shape)
    terr = torch.randn(1, 3, *tg.shape)
    tf = torch.randn(2, 5)
    q = DOMAIN.at_resolution(5.0) if query is None else query
    ex = None
    if n_extra:
        shape = q.shape if hasattr(q, "shape") and not torch.is_tensor(q) else (len(q),)
        ex = torch.randn(2, n_extra, *shape)
    y = m(x, xg, tf, q, terr, tg, ex)
    y.square().mean().backward()
    assert all(p.grad is not None for p in m.parameters() if p.requires_grad)
    assert count_parameters(m) > 0
    return y


@pytest.mark.parametrize("kind", ["crop", "linear"])
def test_lifting(kind):
    assert run(small(**{"lifting.kind": kind})).shape == (2, 2, 149, 172)


@pytest.mark.parametrize("encoder", ["cnn", "linear", "crop"])
def test_terrain_encoder(encoder):
    aux = {"channels": 4, "encoder": encoder, "hidden": 8}
    if encoder == "crop":
        aux.update(modes=[8, 8])
    assert run(small(aux=aux)).shape == (2, 2, 149, 172)


@pytest.mark.parametrize("kind", ["concat", "add", "gating", "attention"])
def test_fusion(kind):
    assert run(small(**{"fusion.kind": kind})).shape == (2, 2, 149, 172)


@pytest.mark.parametrize("name", ["identity", "resnet", "unet", "fno", "ufno", "uno"])
def test_backbone(name):
    bb = {"name": name, "depth": 2}
    if name in ("fno", "ufno", "uno"):
        bb["modes"] = [6, 6]
    assert run(small(backbone=bb)).shape == (2, 2, 149, 172)


def test_residual_backbone():
    assert run(small(backbone={"name": "resnet", "depth": 1, "residual": True})).shape == (2, 2, 149, 172)


@pytest.mark.parametrize("kind", ["crop", "interp", "gno"])
def test_decoder_queries(kind):
    dec = {"kind": kind, "channels": 8, "modes": [8, 8], "radius_km": 30.0}
    cfg = small(decoder=dec)
    assert run(cfg, DOMAIN.near_resolution(10.0)).shape == (2, 2, 74, 86)
    assert run(cfg, DOMAIN.at_resolution(0.5).window(-100, 130, 20, 10)).shape == (2, 2, 20, 40)
    assert run(cfg, torch.tensor([[0.0, 0.0], [50.0, 60.0], [-200.0, -100.0]])).shape == (2, 2, 3)


def test_head_extras():
    assert run(small(), n_extra=5).shape == (2, 2, 149, 172)


def test_no_terrain():
    m = CrossWind(small(), n_in=8, n_terrain=0)
    y = m(torch.randn(1, 8, *DOMAIN.shape), DOMAIN, torch.randn(1, 5), DOMAIN.near_resolution(10.0))
    assert y.shape == (1, 2, 74, 86)


def test_stage_overrides_parse():
    root = Path(__file__).resolve().parents[1]
    cfg = load_config(root / "configs" / "selected.yaml", ["model.backbone.name=fno", "model.lifting.modes=[24,24]"])
    assert cfg["model"]["backbone"]["name"] == "fno" and cfg["model"]["lifting"]["modes"] == [24, 24]
    assert cfg["name"] == "selected" and cfg["data"]["fields"] == ["10u", "10v", "2t", "msl"]
