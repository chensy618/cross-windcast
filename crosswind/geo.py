"""Working plane: Lambert azimuthal equal-area centred at 20 E, 68 N (WGS84), in km; the same
plane as WindCast v1 (windcast/geo.py), its terrain products and its 2.5 km regional grid."""
import numpy as np
from pyproj import Transformer

PROJ4 = "+proj=laea +lat_0=68 +lon_0=20 +x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs"
_fwd = Transformer.from_crs("EPSG:4326", PROJ4, always_xy=True)


def to_plane(lon, lat) -> np.ndarray:
    """Longitude / latitude in degrees, any shape -> plane x / y in km, shape (..., 2)."""
    x, y = _fwd.transform(np.asarray(lon), np.asarray(lat))
    return np.stack([x, y], axis=-1) / 1000.0


def from_plane(x_km, y_km):
    """Plane x / y in km, any shape -> (longitude, latitude) in degrees."""
    inv = Transformer.from_crs(PROJ4, "EPSG:4326", always_xy=True)
    return inv.transform(np.asarray(x_km) * 1000.0, np.asarray(y_km) * 1000.0)
