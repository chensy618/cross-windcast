"""Data sources on the domain: regional forecasts, MET Nordic target, terrain, stations.

All of them read the files on the work disk lazily (memory maps), so a DataLoader worker
only touches the samples it serves.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.vq import kmeans2

from crosswind.grid import DOMAIN, REGIONAL_CROP, Grid


class Regional:
    """MEPS + AROME-Arctic on the common 2.5 km grid (WindCast v1 build_lam_samples.py):
    <stem>.npz (inits, leads, keep, fields, grid_x / grid_y, stations, obs) and
    <stem>_grid.npy (N, L, M, F, 299, 345) float16, cropped to DOMAIN (298 x 344)."""

    def __init__(self, root: Path, stem: str, models: list[str], fields: list[str], leads: list[int]):
        meta = np.load(root / f"{stem}.npz", allow_pickle=True)
        self.meta = {k: meta[k] for k in ("models", "fields", "leads", "inits", "keep", "grid_x", "grid_y",
                                          "station", "xy", "time", "obs", "st_fc")}
        m = self.meta
        gx, gy = m["grid_x"][REGIONAL_CROP[1]], m["grid_y"][REGIONAL_CROP[0]]
        assert np.allclose(gx, DOMAIN.x) and np.allclose(gy, DOMAIN.y), "regional grid does not match DOMAIN"
        self.grid_path = root / f"{stem}_grid.npy"
        self._mm = None
        self.inits = pd.DatetimeIndex(m["inits"])
        all_leads = [int(x) for x in m["leads"]]
        self.lead_idx = [all_leads.index(ld) for ld in leads]
        self.leads = list(leads)
        self.msel = [[str(x) for x in m["models"]].index(mo) for mo in models]
        self.fsel = [[str(x) for x in m["fields"]].index(f) for f in fields]
        self.channels = [f"{mo}:{f}" for mo in models for f in fields]
        self.keep = m["keep"].astype(bool)
        self.grid = DOMAIN

    @property
    def mm(self):
        if self._mm is None:                    # opened lazily, once per DataLoader worker
            self._mm = np.load(self.grid_path, mmap_mode="r")
        return self._mm

    def get(self, n: int, li: int) -> np.ndarray:
        """Raw fields (M * F, 298, 344) float32 of init n, lead index li (into self.leads)."""
        a = np.asarray(self.mm[n, self.lead_idx[li]][self.msel][:, self.fsel][..., REGIONAL_CROP[0], REGIONAL_CROP[1]],
                       np.float32)
        return a.reshape(-1, *a.shape[-2:])

    def mean_wind(self, x: np.ndarray, n_fields: int) -> np.ndarray:
        """Mean 10 m wind of the models (2, H, W) from the raw output of get()."""
        x = x.reshape(len(self.msel), n_fields, *x.shape[-2:])
        return x[:, :2].mean(0)


class Target:
    """MET Nordic v4 10 m wind on DOMAIN at target_res_km (scripts/build_target.py):
    <stem>.npy (T, 2, ny, nx) float16 (NaN = missing), <stem>_times.npy, <stem>_mask.npy."""

    def __init__(self, path_stem: Path, res_km: float):
        self.path = Path(f"{path_stem}.npy")
        self.times = pd.DatetimeIndex(np.load(f"{path_stem}_times.npy"))
        self.mask = np.load(f"{path_stem}_mask.npy")
        self.grid = DOMAIN.at_resolution(res_km)
        assert self.mask.shape == self.grid.shape
        self._mm = None
        self._index = {t: i for i, t in enumerate(self.times)}

    @property
    def mm(self):
        if self._mm is None:
            self._mm = np.load(self.path, mmap_mode="r")
        return self._mm

    def has(self, t) -> bool:
        return t in self._index

    def get(self, t) -> np.ndarray:
        y = np.asarray(self.mm[self._index[t]], np.float32)
        y[:, ~self.mask] = np.nan
        return y


class Terrain:
    """Terrain descriptors on DOMAIN (scripts/build_terrain.py): fields (F, ny, nx), names,
    res_km. z-scored per descriptor over the domain."""

    def __init__(self, path: Path, select="all"):
        d = np.load(path, allow_pickle=True)
        names = [str(x) for x in d["names"]]
        sel = names if select == "all" else list(select or [])
        f = d["fields"][[names.index(s) for s in sel]].astype(np.float32)
        if not sel:                                         # no-terrain ablation
            f = np.zeros((0,) + d["fields"].shape[1:], np.float32)
        mu = np.nanmean(f, (1, 2), keepdims=True) if sel else 0.0
        sd = np.nanstd(f, (1, 2), keepdims=True) + 1e-6 if sel else 1.0
        self.fields = np.nan_to_num((f - mu) / sd)
        self.names = sel
        self.grid: Grid = DOMAIN.at_resolution(float(d["res_km"]))


class Stations:
    """Frost stations of the regional cache: hourly obs (T, S, 2), positions (S, 2) km and
    deterministic spatial groups (k-means on x / y)."""

    def __init__(self, meta: dict, n_groups: int = 5, seed: int = 0):
        self.ids = np.asarray(meta["station"]).astype(str)
        self.xy = np.asarray(meta["xy"], np.float32)
        self.time = pd.DatetimeIndex(meta["time"])
        self.obs = np.asarray(meta["obs"], np.float32)
        self._t = {t: i for i, t in enumerate(self.time)}
        rng = np.random.default_rng(seed)
        _, lab = kmeans2(self.xy.astype(np.float64), n_groups, seed=rng, minit="++")
        order = np.argsort([self.xy[lab == g, 1].mean() for g in range(n_groups)])   # group 0 = southernmost
        self.groups = np.argsort(order)[lab]
        inside = ((self.xy[:, 0] >= DOMAIN.x0) & (self.xy[:, 0] < DOMAIN.x0 + DOMAIN.Lx)
                  & (self.xy[:, 1] >= DOMAIN.y0) & (self.xy[:, 1] < DOMAIN.y0 + DOMAIN.Ly))
        self.inside = inside

    def at(self, t) -> np.ndarray:
        i = self._t.get(t)
        if i is None:
            return np.full((len(self.ids), 2), np.nan, np.float32)
        return self.obs[i]


def save_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=float))
