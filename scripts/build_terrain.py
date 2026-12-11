"""Terrain descriptors on DOMAIN: the auxiliary encoder input (and head extras).

    python scripts/build_terrain.py [--res 1]

Source: WindCast v1 ROOT/static/terrain_descriptors_1km_norway.npz, 28 descriptors on a regular
1 km grid of the same LAEA plane (cell centres at half-integer km; see v1
scripts/build_terrain_descriptors.py). Bilinear interpolation to the DOMAIN cell centres
(offset 0.25 km from the source cells).

Below 1 km this only interpolates the 1 km descriptors, it adds no terrain detail: sub-km
terrain should come from the DTM (v1 static/dtm50, terrain_fine_r200m.zarr) with descriptors
recomputed at that resolution.

OUT OUT_ROOT/static/terrain_<res>km.npz  fields (F, ny, nx) float32, names, res_km
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from crosswind.grid import DOMAIN  # noqa: E402

ROOT = Path("/cluster/work/projects/nn8106k/siyan/windcast")
OUT = Path("/cluster/work/projects/nn8106k/siyan/cross-windcast/static")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", type=float, default=1.0)
    ap.add_argument("--src", default=str(ROOT / "static" / "terrain_descriptors_1km_norway.npz"))
    ap.add_argument("--out", default=str(OUT), help="output directory")
    args = ap.parse_args()
    if args.res < 1.0:
        print("warning: interpolating 1 km descriptors below 1 km adds no terrain detail")
    d = np.load(args.src, allow_pickle=True)
    xy = d["xy"]
    xs, ys = xy[0, :, 0].astype(np.float64), xy[:, 0, 1].astype(np.float64)
    assert np.allclose(np.diff(xs), 1.0) and np.allclose(np.diff(ys), 1.0), "source is not a regular 1 km grid"
    g = DOMAIN.at_resolution(args.res)
    pts = g.points()[:, ::-1]                                            # (y, x) order
    names = [str(n) for n in d["names"]]
    fields = d["fields"]                                                 # read once (npz re-reads per access)
    out = np.empty((len(names), *g.shape), np.float32)
    for i, n in enumerate(names):
        f = fields[i].astype(np.float64)
        if n.startswith("aspect"):                                       # undefined on flat cells
            f = np.nan_to_num(f)
        it = RegularGridInterpolator((ys, xs), f, bounds_error=True)
        out[i] = it(pts).reshape(g.shape)
    bad = ~np.isfinite(out)
    if bad.any():
        print(f"filling {bad.sum()} non-finite values with 0 ({[n for n, b in zip(names, bad.any((1, 2))) if b]})")
        out[bad] = 0.0
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"terrain_{args.res:g}km.npz"
    np.savez(path, fields=out, names=np.array(names), res_km=args.res)
    print(f"wrote {path} {out.shape}")


if __name__ == "__main__":
    main()
