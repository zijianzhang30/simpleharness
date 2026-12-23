"""Orthographic view of observed surfaces from one calibrated RGB-D frame."""

from dataclasses import dataclass
from operator import index

import numpy as np


def _integer(value):
    if isinstance(value, (bool, np.bool_)):
        raise TypeError("expected an integer grid index")
    return index(value)


@dataclass(frozen=True, repr=False, eq=False)
class HeightMap:
    z: np.ndarray
    center_xy: tuple[float, float]
    cell_m: float

    def xy(self, row, col):
        """World coordinates of a cell centre, even for an unobserved cell."""
        i, j = _integer(row), _integer(col)
        n = len(self.z)
        if not (0 <= i < n and 0 <= j < n):
            raise ValueError("outside height map")
        x, y = self.center_xy
        return x + (i - n // 2) * self.cell_m, y + (j - n // 2) * self.cell_m

    def __repr__(self):
        # Keep the policy's printed view compact. Percentile clipping is display only.
        seen = np.isfinite(self.z)
        header = (f"World XY (m), row down +X, column right +Y, cell={self.cell_m:g}, "
                  f"center={self.center_xy}, ?=unknown")
        if not seen.any():
            return header + "\nNo observed surfaces"
        low, high = np.percentile(self.z[seen], (5, 95))
        scale = np.array(list(".:-=+*#%@"))
        levels = (self.z[seen] - low) / max(high - low, .001)
        chars = np.full(self.z.shape, "?")
        chars[seen] = scale[np.rint(np.clip(levels, 0, 1) * (len(scale) - 1)).astype(int)]
        lines = [header, f"Visible max Z (m), .:-=+*#%@ low to high, clipped {low:.3f}..{high:.3f}",
                 "   " + "".join(str(j % 10) for j in range(len(chars)))]
        lines.extend(f"{i:2} " + "".join(row) for i, row in enumerate(chars))
        return "\n".join(lines)


def heightmap(camera, depth, center_xy, *, n=41, cell_m=.01):
    """Bin visible XYZ points by nearest world XY cell. Never fill occlusions."""
    n = _integer(n)
    if not 3 <= n <= 81 or n % 2 == 0:
        raise ValueError("n must be odd and between 3 and 81")
    center = np.asarray(center_xy, dtype=float)
    if center.shape != (2,) or not np.isfinite(center).all():
        raise ValueError("expected a finite world (x, y) centre")
    cell_m = float(cell_m)
    if not np.isfinite(cell_m) or cell_m <= 0:
        raise ValueError("cell_m must be positive and finite")
    if depth.shape != (camera.height, camera.width):
        raise ValueError("depth and camera dimensions differ")
    rows, cols = np.nonzero(np.isfinite(depth) & (depth > 0))
    pixels = np.column_stack((cols, rows, np.ones_like(rows)))
    rays = pixels @ np.linalg.inv(camera.raster_intrinsics).T
    pose = camera.camera_to_world
    xyz = (rays * depth[rows, cols, None]) @ pose[:3, :3].T + pose[:3, 3]
    # Half-open bins make points exactly on shared boundaries unambiguous.
    grid = (xyz[:, :2] - center) / cell_m + n / 2
    inside = ((grid >= 0) & (grid < n)).all(axis=1)
    i, j = grid[inside].astype(int).T
    z = np.full((n, n), np.nan)
    np.fmax.at(z, (i, j), xyz[inside, 2])
    z.setflags(write=False)
    return HeightMap(z, tuple(center.tolist()), cell_m)
