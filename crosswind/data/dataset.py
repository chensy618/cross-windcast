"""Samples (init, lead) for training and evaluation.

A sample exists when the run is complete (keep), both its init and valid time fall inside
the split (no target overlap between splits), and the MET Nordic target exists at the valid
time. Each item:

    x      (8, 298, 344)   z-scored MEPS + AROME-Arctic fields (train statistics)
    uv     (2, 298, 344)   their mean 10 m wind, m/s (residual objective, head extras)
    tfeat  (5,)            lead / 66, hour and day-of-year sin / cos of the valid time
    y      (2, ny, nx)     MET Nordic 10 m wind, m/s, NaN outside the target mask
    obs    (S, 2)          station 10 m wind at the valid time, m/s (NaN if missing)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from crosswind.config import config_hash
from crosswind.data.sources import Regional, Stations, Target, Terrain, save_json


def time_features(valid: pd.Timestamp, lead: int) -> np.ndarray:
    h, d = valid.hour, valid.dayofyear
    return np.array([lead / 66.0, np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24),
                     np.sin(2 * np.pi * d / 366), np.cos(2 * np.pi * d / 366)], np.float32)


class Sources:
    """The shared, read-only sources of one data config (built once, passed to every split)."""

    def __init__(self, dcfg: dict):
        root, out = Path(dcfg["root"]), Path(dcfg["out_root"])
        self.cfg = dcfg
        self.regional = Regional(root, dcfg["regional"], dcfg["models"], dcfg["fields"], dcfg["leads"])
        self.target = Target(out / dcfg["target"], dcfg["target_res_km"])
        self.terrain = Terrain(out / dcfg["terrain"], dcfg.get("terrain_fields", "all"))
        self.stations = Stations(self.regional.meta, dcfg.get("station_groups", 5))
        self.n_fields = len(dcfg["fields"])
        self.stats_path = out / "stats" / f"stats_{config_hash({k: dcfg[k] for k in ('regional', 'models', 'fields', 'leads', 'target', 'splits')})}.json"

    def samples(self, split: str) -> np.ndarray:
        """A split is one [start, end] range or a list of them; init and valid time of a
        sample fall inside the same range."""
        ranges = self.cfg["splits"][split]
        if not isinstance(ranges[0], (list, tuple)):
            ranges = [ranges]
        R = self.regional
        out = []
        for a, b in ranges:
            a, b = pd.Timestamp(a), pd.Timestamp(b) + pd.Timedelta(hours=23)
            for n, t0 in enumerate(R.inits):
                if not R.keep[n] or not (a <= t0 <= b):
                    continue
                for li, ld in enumerate(R.leads):
                    vt = t0 + pd.Timedelta(hours=ld)
                    if vt <= b and self.target.has(vt):
                        out.append((n, li))
        return np.array(out, np.int64).reshape(-1, 2)

    def stats(self, max_samples: int = 400) -> dict:
        """Per-channel mean / std of the inputs and the target wind std, from the train split."""
        if self.stats_path.exists():
            return json.loads(self.stats_path.read_text())
        idx = self.samples("train")
        rng = np.random.default_rng(0)
        idx = idx[rng.choice(len(idx), min(max_samples, len(idx)), replace=False)]
        xs, ys = [], []
        for n, li in idx:
            xs.append(self.regional.get(n, li)[:, ::4, ::4])
            vt = self.regional.inits[n] + pd.Timedelta(hours=self.regional.leads[li])
            ys.append(self.target.get(vt)[:, ::8, ::8])
        x, y = np.stack(xs), np.stack(ys)
        st = {"x_mean": np.nanmean(x, (0, 2, 3)).tolist(), "x_std": (np.nanstd(x, (0, 2, 3)) + 1e-6).tolist(),
              "y_std": float(np.nanstd(y)), "channels": self.regional.channels, "n_samples": len(idx)}
        save_json(self.stats_path, st)
        return st


class WindDataset(Dataset):
    def __init__(self, src: Sources, split: str, stats: dict):
        self.src, self.split = src, split
        self.idx = src.samples(split)
        self.mu = np.asarray(stats["x_mean"], np.float32)[:, None, None]
        self.sd = np.asarray(stats["x_std"], np.float32)[:, None, None]

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        n, li = (int(v) for v in self.idx[i])
        R = self.src.regional
        x = R.get(n, li)
        ld = R.leads[li]
        vt = R.inits[n] + pd.Timedelta(hours=ld)
        return {"x": torch.from_numpy(np.nan_to_num((x - self.mu) / self.sd)),
                "uv": torch.from_numpy(np.nan_to_num(R.mean_wind(x, self.src.n_fields))),
                "tfeat": torch.from_numpy(time_features(vt, ld)),
                "y": torch.from_numpy(self.src.target.get(vt)),
                "obs": torch.from_numpy(self.src.stations.at(vt)),
                "n": n, "li": li}
