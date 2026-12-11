"""MET Nordic v4 10 m wind on DOMAIN at 1 km: the training target.

    python scripts/build_target.py [--src metnordic_st] [--start 2025-04-01 --end 2026-11-30] [--limit 8]

Source: WindCast v1 ROOT/<src>/YYYY/mn_YYYYMMDDTHH.nc (u10 / v10, earth-relative, 6-hourly, the
native 1 km Lambert grid of MET Nordic; download_metnordic.py --window stations) and its
static.nc (latitude / longitude). The native cells are put on the cell centres of
DOMAIN.at_resolution(1) (745 x 860, windcast LAEA plane) by linear (barycentric)
interpolation; the weights are computed once. Cells outside the source window are masked
(about 17 % of the domain for metnordic_st: strips on the west and east edges).

OUT OUT_ROOT/target/metnordic_1km.npy        (T, 2, 745, 860) float16, NaN = missing
    OUT_ROOT/target/metnordic_1km_times.npy  (T,) datetime64[h]
    OUT_ROOT/target/metnordic_1km_mask.npy   (745, 860) bool, inside the source window
"""
import argparse
import sys
from pathlib import Path

import netCDF4
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.spatial import Delaunay

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from crosswind.geo import to_plane  # noqa: E402
from crosswind.grid import DOMAIN  # noqa: E402

ROOT = Path("/cluster/work/projects/nn8106k/siyan/windcast")
OUT = Path("/cluster/work/projects/nn8106k/siyan/cross-windcast/target")


def weights(src_xy: np.ndarray, dst_xy: np.ndarray):
    """Sparse barycentric interpolation matrix (P_dst, N_src) and the inside mask."""
    tri = Delaunay(src_xy)
    s = tri.find_simplex(dst_xy)
    inside = s >= 0
    T = tri.transform[s[inside]]
    b = np.einsum("pij,pj->pi", T[:, :2], dst_xy[inside] - T[:, 2])
    bary = np.c_[b, 1 - b.sum(1)]
    rows = np.repeat(np.where(inside)[0], 3)
    cols = tri.simplices[s[inside]].ravel()
    return csr_matrix((bary.ravel(), (rows, cols)), shape=(len(dst_xy), len(src_xy))), inside


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="metnordic_st")
    ap.add_argument("--start", default="2025-04-01")
    ap.add_argument("--end", default="2026-11-30")
    ap.add_argument("--res", type=float, default=1.0)
    ap.add_argument("--limit", type=int, default=None, help="first N times only (test)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    src = ROOT / args.src
    grid = DOMAIN.at_resolution(args.res)
    stem = Path(args.out) if args.out else OUT / f"metnordic_{args.res:g}km"
    stem.parent.mkdir(parents=True, exist_ok=True)

    st = netCDF4.Dataset(src / "static.nc")
    xy = to_plane(st["longitude"][:], st["latitude"][:]).reshape(-1, 2)
    W, inside = weights(xy, grid.points())
    mask = inside.reshape(grid.shape)
    print(f"{grid.shape} cells, {mask.mean():.1%} inside the {args.src} window", flush=True)

    times = [t for t in pd.date_range(args.start, args.end + " 18:00", freq="6h")
             if (src / f"{t:%Y}" / f"mn_{t:%Y%m%dT%H}.nc").exists()]
    times = times[:args.limit] if args.limit else times
    arr = np.lib.format.open_memmap(f"{stem}.npy", mode="w+", dtype=np.float16, shape=(len(times), 2, *grid.shape))
    for i, t in enumerate(times):
        with netCDF4.Dataset(src / f"{t:%Y}" / f"mn_{t:%Y%m%dT%H}.nc") as ds:
            for c, v in enumerate(("u10", "v10")):
                a = np.ma.filled(np.ma.asarray(ds[v][:]).astype(np.float64), np.nan).ravel()
                ok = np.isfinite(a)
                num = W @ np.where(ok, a, 0.0)
                den = W @ ok.astype(np.float64)
                out = np.where(den > 0.999, num / np.maximum(den, 1e-9), np.nan)   # NaN if any corner is missing
                out[~inside] = np.nan
                arr[i, c] = out.reshape(grid.shape).astype(np.float16)
        if i % 200 == 0:
            print(f"{i}/{len(times)} {t}", flush=True)
    arr.flush()
    np.save(f"{stem}_times.npy", np.array(times, dtype="datetime64[h]"))
    np.save(f"{stem}_mask.npy", mask)
    print(f"wrote {stem}.npy {arr.shape} ({times[0]} .. {times[-1]})")


if __name__ == "__main__":
    main()
