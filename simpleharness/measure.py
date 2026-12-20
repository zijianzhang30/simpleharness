"""Statistics of calibrated visible surfaces inside a saved RGB-D crop."""
from dataclasses import dataclass, field
from operator import index

import numpy as np


@dataclass(frozen=True, slots=True)
class Region:
    center: tuple[float, float, float]
    size: tuple[float, float, float]
    yaw: float | None
    points: np.ndarray = field(repr=False, compare=False)

    def __repr__(self):
        return (f"Region(center={self.center}, size={self.size}, yaw={self.yaw}, "
                f"n={len(self.points)})")


def measure_region(camera, depth, box, z_band=None):
    """Return normalized arguments and statistics, or None for insufficient support."""
    def pixel(v):
        if isinstance(v, (bool, np.bool_)):
            raise TypeError("use integer pixel boundaries")
        return index(v)

    top, left, bottom, right = map(pixel, box)
    box = top, left, bottom, right
    if depth.shape != (camera.height, camera.width):
        raise ValueError("depth shape differs from calibration")
    if not (0 <= top < bottom <= camera.height and 0 <= left < right <= camera.width):
        raise ValueError("box must be inside the frame, with exclusive bottom/right")
    if z_band is not None:
        lo, hi = map(float, z_band)
        if not np.isfinite([lo, hi]).all() or lo > hi:
            raise ValueError("expected an increasing pair of finite world heights")
        z_band = lo, hi

    z = depth[top:bottom, left:right]
    rows, cols = np.nonzero(np.isfinite(z) & (z > 0))
    pixels = np.column_stack((cols + left, rows + top, np.ones(len(rows))))
    rays = pixels @ np.linalg.inv(camera.raster_intrinsics).T
    pose = camera.camera_to_world
    xyz = (rays * z[rows, cols, None]) @ pose[:3, :3].T + pose[:3, 3]
    if z_band is not None:
        xyz = xyz[(xyz[:, 2] >= lo) & (xyz[:, 2] <= hi)]
    if len(xyz) < 5:
        return box, z_band, None

    low, high = np.percentile(xyz, [5, 95], axis=0)
    # Bound extreme returns for direction only. Keep the entire valid cloud available.
    xy = np.clip(xyz[:, :2], low[:2], high[:2])
    values, axes = np.linalg.eigh(np.cov(xy, rowvar=False))
    yaw = None
    if values[1] > max(1e-12, 1.44 * values[0]):
        x, y = axes[:, 1]
        yaw = float((np.arctan2(y, x) + np.pi/2) % np.pi - np.pi/2)
    points = np.frombuffer(xyz.tobytes(), dtype=xyz.dtype).reshape(-1, 3)
    region = Region(tuple(((low+high)/2).tolist()), tuple((high-low).tolist()), yaw, points)
    return box, z_band, region
