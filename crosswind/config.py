"""YAML configs with inheritance and command-line overrides.

A config may name a parent with `inherit: <path relative to it>`; the child is deep-merged
over the parent. Overrides: --set model.backbone.name=fno model.lifting.modes=[32,32]
(values parsed as YAML).
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import yaml


def deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path: str | Path, overrides: list[str] | None = None) -> dict:
    path = Path(path)
    cfg = yaml.safe_load(path.read_text()) or {}
    parent = cfg.pop("inherit", None)
    if parent:
        cfg = deep_merge(load_config(path.parent / parent), cfg)
    for o in overrides or []:
        key, _, val = o.partition("=")
        d = cfg
        *head, last = key.split(".")
        for k in head:
            d = d.setdefault(k, {})
        d[last] = yaml.safe_load(val)
    return cfg


def config_hash(cfg: dict, n: int = 8) -> str:
    return hashlib.sha1(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:n]


def checkpoint_path(run: str | Path) -> Path:
    """The checkpoint a run is evaluated with: <run>/<train.select>.pt (best | last).

    Runs written before train.select existed have only best.pt.
    """
    run = Path(run)
    cfg_file = run / "config.yaml"
    select = "best"
    if cfg_file.exists():
        select = (yaml.safe_load(cfg_file.read_text()).get("train") or {}).get("select", "best")
    if select not in ("best", "last"):
        raise ValueError(f"train.select must be best or last, got {select!r}")
    return run / f"{select}.pt"
