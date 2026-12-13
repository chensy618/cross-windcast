"""Forecast with a trained run: a continuous 10 m wind field at any resolution (default 300 m)
and / or the wind at arbitrary points, from one MEPS + AROME-Arctic run of the regional cache.

    # 300 m field over the whole domain, leads 0..36 h
    python -m crosswind.predict --run OUT_ROOT/runs/baseline/seed0 --init 2026-10-05T00 \\
        --leads 0 6 12 18 24 30 36 --res 0.3 --out field.nc
    # a window only (x_min y_min width height, km on the working plane)
    python -m crosswind.predict --run ... --init ... --res 0.3 --window -100 130 100 100 --out win.nc
    # points: a CSV with columns lon, lat (other columns, e.g. name, are kept)
    python -m crosswind.predict --run ... --init ... --points sites.csv --out sites_pred.csv
    python -m crosswind.predict --run ... --init ... --lonlat 18.95,69.65 19.0,69.7 --out p.csv

The model is trained on the 1 km MET Nordic target; its decoder evaluates the same latent field
at any query, so the 300 m grid and the points are zero-shot queries of one continuous field.
300 m does not divide the domain extent (860 x 745 km): the grid has the cell count closest to
the requested resolution (2867 x 2483 cells, 299.97 x 300.04 m). It is decoded in tiles of
--tile cells per side to bound GPU memory. MET Nordic covers 83 % of the domain: outside its
window (mask variable) the field is not supervised by the grid loss.

Outputs: .nc (xarray: u10 / v10 (lead, y, x), lon / lat, x / y km, mask) or .npz for a grid;
.csv for points (one row per point and lead: u10, v10, speed, direction from, degrees).
u10 / v10 are earth-relative (east / north), as the MET Nordic target the model is trained on.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from crosswind.config import checkpoint_path
from crosswind.data.dataset import time_features
from crosswind.grid import DOMAIN, Grid, sample
from crosswind.train import build


def load_run(run: Path, device):
    ck = torch.load(checkpoint_path(run), map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    src, stats, _, model, runner = build(cfg, device, splits=())
    model.load_state_dict(ck["model"])
    model.eval()
    return cfg, src, stats, runner


def make_batch(src, stats, init: pd.Timestamp, lead: int, device) -> dict:
    """The model input of one (init, lead), as WindDataset builds it (without targets)."""
    R = src.regional
    hit = np.where(R.inits == init)[0]
    if not len(hit):
        raise SystemExit(f"init {init} is not in the regional cache ({R.inits[0]} .. {R.inits[-1]})")
    n = int(hit[0])
    if not R.keep[n]:
        print(f"warning: init {init} is incomplete in the cache (keep = False)")
    if lead not in R.leads:
        raise SystemExit(f"lead {lead} h not in the configured leads {R.leads}")
    li = R.leads.index(lead)
    x = R.get(n, li)
    mu = np.asarray(stats["x_mean"], np.float32)[:, None, None]
    sd = np.asarray(stats["x_std"], np.float32)[:, None, None]
    vt = init + pd.Timedelta(hours=lead)
    b = {"x": np.nan_to_num((x - mu) / sd), "uv": np.nan_to_num(R.mean_wind(x, src.n_fields)),
         "tfeat": time_features(vt, lead)}
    return {k: torch.from_numpy(np.ascontiguousarray(v))[None].to(device) for k, v in b.items()}


def tiles(g: Grid, tile: int):
    """Sub-grids of g (same cell size) of at most tile x tile cells, with their index slices."""
    for j0 in range(0, g.ny, tile):
        for i0 in range(0, g.nx, tile):
            nj, ni = min(tile, g.ny - j0), min(tile, g.nx - i0)
            sub = Grid(g.x0 + i0 * g.dx, g.y0 + j0 * g.dy, ni * g.dx, nj * g.dy, ni, nj)
            yield (slice(j0, j0 + nj), slice(i0, i0 + ni)), sub


def predict_grid(runner, b, g: Grid, tile: int) -> np.ndarray:
    z = runner.encode(b)
    out = np.empty((2, g.ny, g.nx), np.float32)
    for (sj, si), sub in tiles(g, tile):
        out[:, sj, si] = runner.predict(b, sub, z)[0].float().cpu().numpy()
    return out


def target_mask(src, g: Grid) -> np.ndarray:
    """MET Nordic window (the supervised area) on g, nearest neighbour from the target mask."""
    T = src.target
    i = np.clip(np.floor((g.x - T.grid.x0) / T.grid.dx).astype(int), 0, T.grid.nx - 1)
    j = np.clip(np.floor((g.y - T.grid.y0) / T.grid.dy).astype(int), 0, T.grid.ny - 1)
    return T.mask[np.ix_(j, i)]


def read_points(args) -> pd.DataFrame:
    if args.points:
        df = pd.read_csv(args.points)
        if not {"lon", "lat"} <= set(df.columns):
            raise SystemExit(f"{args.points}: needs columns lon, lat")
        return df
    return pd.DataFrame([[float(v) for v in s.split(",")] for s in args.lonlat], columns=["lon", "lat"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--init", required=True, help="init time of the MEPS / AROME-Arctic run, e.g. 2026-10-05T00")
    ap.add_argument("--leads", type=int, nargs="+", default=None, help="default: all configured leads")
    ap.add_argument("--res", type=float, default=0.3, help="grid resolution, km")
    ap.add_argument("--window", type=float, nargs=4, default=None, metavar=("X_MIN", "Y_MIN", "W", "H"))
    ap.add_argument("--points", default=None, help="CSV with columns lon, lat")
    ap.add_argument("--lonlat", nargs="+", default=None, help="points as lon,lat")
    ap.add_argument("--tile", type=int, default=512)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg, src, stats, runner = load_run(Path(args.run), device)
    init = pd.Timestamp(args.init)
    leads = args.leads or list(src.regional.leads)
    out = Path(args.out)
    amp = torch.autocast(device.type, dtype=torch.bfloat16, enabled=cfg["train"]["amp"] == "bf16")

    if args.points or args.lonlat:
        from crosswind.geo import to_plane
        df = read_points(args)
        xy = to_plane(df["lon"].to_numpy(), df["lat"].to_numpy()).astype(np.float32)
        inside = ((xy[:, 0] >= DOMAIN.x0) & (xy[:, 0] < DOMAIN.x0 + DOMAIN.Lx)
                  & (xy[:, 1] >= DOMAIN.y0) & (xy[:, 1] < DOMAIN.y0 + DOMAIN.Ly))
        if not inside.all():
            print(f"warning: {int((~inside).sum())} point(s) outside the domain: NaN")
        q = torch.from_numpy(xy).to(device)
        rows = []
        with torch.no_grad(), amp:
            for ld in leads:
                b = make_batch(src, stats, init, ld, device)
                uv = runner.predict(b, q)[0].float().cpu().numpy()          # (2, P)
                uv[:, ~inside] = np.nan
                r = df.copy()
                r["init"], r["lead_h"], r["valid"] = init, ld, init + pd.Timedelta(hours=ld)
                r["u10"], r["v10"] = uv[0], uv[1]
                r["speed"] = np.hypot(uv[0], uv[1])
                r["direction"] = (270.0 - np.degrees(np.arctan2(uv[1], uv[0]))) % 360.0   # from, true north
                rows.append(r)
        pd.concat(rows).to_csv(out, index=False, float_format="%.3f")
        print(f"wrote {out} ({len(df)} points x {len(leads)} leads)")
        return

    g = DOMAIN.near_resolution(args.res)
    if args.window:
        g = g.window(*args.window)
    print(f"grid {g.ny} x {g.nx} cells of {g.dx * 1000:.2f} x {g.dy * 1000:.2f} m, {len(leads)} lead(s)")
    fields = []
    with torch.no_grad(), amp:
        for ld in leads:
            fields.append(predict_grid(runner, make_batch(src, stats, init, ld, device), g, args.tile))
    uv = np.stack(fields)                                                    # (L, 2, ny, nx)
    mask = target_mask(src, g)
    from crosswind.geo import from_plane
    X, Y = np.meshgrid(g.x, g.y)
    lon, lat = (a.astype(np.float32) for a in from_plane(X, Y))
    valid = (init + pd.to_timedelta(leads, unit="h")).values
    if out.suffix == ".nc":
        import xarray as xr
        ds = xr.Dataset(
            {"u10": (("lead", "y", "x"), uv[:, 0]), "v10": (("lead", "y", "x"), uv[:, 1]),
             "lon": (("y", "x"), lon), "lat": (("y", "x"), lat), "mask": (("y", "x"), mask.astype(np.int8))},
            coords={"lead": np.asarray(leads, np.int32), "valid_time": ("lead", valid),
                    "x": g.x.astype(np.float64), "y": g.y.astype(np.float64)},
            attrs={"run": str(args.run), "init": str(init), "res_km": args.res,
                   "crs": "+proj=laea +lat_0=68 +lon_0=20 +datum=WGS84 +units=km",
                   "note": "u10 / v10 earth-relative (east / north, as the MET Nordic target), m/s; "
                           "mask = 1 inside the MET Nordic window"})
        enc = {v: {"zlib": True, "complevel": 4} for v in ("u10", "v10", "lon", "lat")}
        ds.to_netcdf(out, encoding=enc)
    else:
        np.savez_compressed(out, u10=uv[:, 0], v10=uv[:, 1], lon=lon, lat=lat, x=g.x, y=g.y, mask=mask,
                            leads=np.asarray(leads), init=str(init))
    print(f"wrote {out} {uv.shape}")


if __name__ == "__main__":
    main()
