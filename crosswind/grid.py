"""Grids on the windcast working plane (LAEA 20 E 68 N, km) and sampling between them.

Convention: a Grid is a rectangle [x0, x0 + Lx) x [y0, y0 + Ly) split into nx x ny equal cells;
values live at the cell centres x0 + (i + 0.5) * Lx / nx. Arrays are (..., ny, nx) with y
increasing along the rows (south -> north). Two grids with the same rectangle differ only in
their resolution, which is what the spectral lifting / projection need to be exactly consistent.

DOMAIN is the regional window of WindCast (MEPS + AROME-Arctic common 2.5 km grid,
scripts/build_lam_samples.py of windcast) cut to 298 x 344 cells, so that its extent
(745 x 860 km) is a whole number of cells at 5, 2.5, 1, 0.5 and 0.1 km.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# torch is imported inside the sampling functions only, so that the Grid geometry (and the
# data build scripts) run in CPU environments without torch.


@dataclass(frozen=True)
class Grid:
    x0: float
    y0: float
    Lx: float
    Ly: float
    nx: int
    ny: int

    @property
    def shape(self) -> tuple[int, int]:
        return self.ny, self.nx

    @property
    def dx(self) -> float:
        return self.Lx / self.nx

    @property
    def dy(self) -> float:
        return self.Ly / self.ny

    @property
    def x(self) -> np.ndarray:
        return self.x0 + (np.arange(self.nx) + 0.5) * self.dx

    @property
    def y(self) -> np.ndarray:
        return self.y0 + (np.arange(self.ny) + 0.5) * self.dy

    def points(self) -> np.ndarray:
        """Cell centres (ny * nx, 2) km, row-major."""
        X, Y = np.meshgrid(self.x, self.y)
        return np.stack([X.ravel(), Y.ravel()], -1)

    def at_resolution(self, res_km: float) -> "Grid":
        """The same rectangle at another resolution (must divide the extent)."""
        nx, ny = self.Lx / res_km, self.Ly / res_km
        if abs(nx - round(nx)) > 1e-6 or abs(ny - round(ny)) > 1e-6:
            raise ValueError(f"{res_km} km does not divide the extent {self.Lx} x {self.Ly} km")
        return Grid(self.x0, self.y0, self.Lx, self.Ly, int(round(nx)), int(round(ny)))

    def near_resolution(self, res_km: float) -> "Grid":
        """The same rectangle with the cell count closest to res_km (cells need not be square)."""
        return self.with_shape(max(1, round(self.Ly / res_km)), max(1, round(self.Lx / res_km)))

    def with_shape(self, ny: int, nx: int) -> "Grid":
        return Grid(self.x0, self.y0, self.Lx, self.Ly, nx, ny)

    def window(self, x_min: float, y_min: float, width: float, height: float) -> "Grid":
        """A sub-rectangle at this grid's resolution, snapped to its cells. Not a periodic
        domain of its own: use it only as a query for decoders, never as an input grid."""
        i0 = int(np.floor((x_min - self.x0) / self.dx))
        j0 = int(np.floor((y_min - self.y0) / self.dy))
        nx, ny = int(round(width / self.dx)), int(round(height / self.dy))
        return Grid(self.x0 + i0 * self.dx, self.y0 + j0 * self.dy, nx * self.dx, ny * self.dy, nx, ny)

    def contains(self, other: "Grid") -> bool:
        e = 1e-6
        return (other.x0 >= self.x0 - e and other.y0 >= self.y0 - e
                and other.x0 + other.Lx <= self.x0 + self.Lx + e and other.y0 + other.Ly <= self.y0 + self.Ly + e)

    def key(self) -> tuple:
        return (round(self.x0, 6), round(self.y0, 6), round(self.Lx, 6), round(self.Ly, 6), self.nx, self.ny)


DOMAIN = Grid(x0=-411.25, y0=-341.25, Lx=860.0, Ly=745.0, nx=344, ny=298)   # 2.5 km
REGIONAL_CROP = (slice(0, 298), slice(0, 344))   # rows / cols of the 299 x 345 windcast cache kept


def to_unit(xy: "torch.Tensor", grid: Grid) -> "torch.Tensor":
    """Plane coordinates (..., 2) km -> grid_sample coordinates in [-1, 1] (align_corners=False)."""
    import torch
    u = (xy[..., 0] - grid.x0) / grid.Lx * 2 - 1
    v = (xy[..., 1] - grid.y0) / grid.Ly * 2 - 1
    return torch.stack([u, v], -1)


def query_points(query: "Grid | torch.Tensor", device=None) -> "torch.Tensor":
    """Grid -> its cell centres (P, 2); points (P, 2) are returned unchanged."""
    import torch
    if isinstance(query, Grid):
        return torch.tensor(query.points(), dtype=torch.float32, device=device)
    return query


def _aligned_window(grid: Grid, query: Grid):
    """If query's rectangle lies inside grid with its edges on grid's cell edges: the slice
    (j0, j1, i0, i1) of grid covering it and the corresponding sub-grid; else None."""
    if not grid.contains(query):
        return None
    fi0, fj0 = (query.x0 - grid.x0) / grid.dx, (query.y0 - grid.y0) / grid.dy
    fi1, fj1 = fi0 + query.Lx / grid.dx, fj0 + query.Ly / grid.dy
    idx = [round(v) for v in (fj0, fj1, fi0, fi1)]
    if max(abs(v - r) for v, r in zip((fj0, fj1, fi0, fi1), idx)) > 1e-6:
        return None
    j0, j1, i0, i1 = idx
    return (j0, j1, i0, i1), Grid(query.x0, query.y0, query.Lx, query.Ly, i1 - i0, j1 - j0)


def sample(field: "torch.Tensor", grid: Grid, query: "Grid | torch.Tensor", mode: str = "bilinear",
           antialias: bool = True) -> "torch.Tensor":
    """Interpolate field (B, C, ny, nx) on grid at query: a Grid -> (B, C, qny, qnx); points
    (P, 2) km -> (B, C, P). Coarser query grids with the same rectangle are antialiased (area
    averaging), so the result is a fair restriction rather than point sampling; a window whose
    edges fall on cell edges of grid is cropped first and treated the same way."""
    import torch
    import torch.nn.functional as F
    B = field.shape[0]
    if isinstance(query, Grid):
        if query.key()[:4] == grid.key()[:4]:
            if query.shape == grid.shape:
                return field
            coarser = query.nx < grid.nx
            ry, rx = grid.ny / query.ny, grid.nx / query.nx
            if antialias and coarser and ry == int(ry) and rx == int(rx):     # exact area mean
                return F.avg_pool2d(field, (int(ry), int(rx)))
            return F.interpolate(field, size=query.shape, mode=mode, align_corners=False,
                                 antialias=antialias and coarser and mode in ("bilinear", "bicubic"))
        sub = _aligned_window(grid, query)
        if sub is not None:
            (j0, j1, i0, i1), g = sub
            return sample(field[..., j0:j1, i0:i1], g, query, mode, antialias)
        pts = query_points(query, field.device)
        out = sample(field, grid, pts, mode, antialias)
        return out.reshape(B, -1, query.ny, query.nx)
    g = to_unit(query.to(field.device, torch.float32), grid)[None, None].expand(B, -1, -1, -1)
    return F.grid_sample(field, g.to(field.dtype), mode=mode, align_corners=False,
                         padding_mode="border")[:, :, 0]
