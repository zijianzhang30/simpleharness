"""Read-only synchronized observations for metric geometry. Never issues robot motion."""
from dataclasses import dataclass
from math import isfinite

import numpy as np

from .geometry import Camera
from .inspection import crop_rgb
from .self_calibration import calibrate
from .stereo import locate, rays, table_height


@dataclass(frozen=True)
class View:
    camera: Camera
    rgb: np.ndarray
    time_s: float
    source: str
    depth: np.ndarray | None = None

    def __post_init__(self):
        hw = self.camera.height, self.camera.width
        if self.rgb.shape != (*hw, 3) or self.rgb.dtype != np.uint8:
            raise ValueError('expected rectified uint8 RGB at calibration resolution')
        if self.depth is not None and (self.depth.shape != hw or self.depth.dtype.kind != 'f'):
            raise ValueError('use aligned optical depth in floating-point metres')
        if not isfinite(self.time_s) or not self.source:
            raise ValueError('provide a capture time and calibration source')


def fit_fixed(training, checks, *, intrinsics=None, cache=None, rig=None):
    """Refit or verify the existing agentview calibration using measured robot landmarks.

    Landmark observations use the existing calibrator's raster convention, whose
    pixel centres are at (row+.5, col+.5). Return integer-centre intrinsics.
    """
    fit = calibrate(training, checks, intrinsics=intrinsics, cache=cache, rig=rig)
    c = fit.camera
    k = c.intrinsics.copy()
    k[:2, 2] -= .5
    return Camera(k, c.camera_to_world, c.width, c.height), fit


class Views:
    """Use one common robot frame and clock. Caller specifies the tolerated timing errors."""

    def __init__(self, views, *, now_s, max_age_s, max_skew_s):
        if not views or not all(map(isfinite, (now_s, max_age_s, max_skew_s))):
            raise ValueError('need timed observations')
        times = [v.time_s for v in views.values()]
        if max(times) > now_s or now_s-min(times) > max_age_s or max(times)-min(times) > max_skew_s:
            raise ValueError('stale, future or unsynchronized frames')
        self.views = dict(views)
        self.images = {name: v.rgb for name, v in views.items()}
        self.cameras = {name: v.camera for name, v in views.items()}

    def look(self, name, *, crop=None, zoom=1, marks=()):
        """Inspect this synchronized snapshot. All depth queries use the original raster."""
        return crop_rgb(self.images[name], crop, zoom, marks)

    def pixel_to_3d(self, name, pixel_rc, *, bounds, pair=None, z=None):
        view = self.views[name]
        depth = view.depth if z is None and pair is None else None
        return locate(self.images, self.cameras, name, pixel_rc, depth=depth, z=z, pair=pair,
                      bounds=bounds)

    def table(self, name, *, bounds, far_y=None):
        view = self.views[name]
        if view.depth is not None:
            result = depth_table(view, bounds)
            if result['z'] is not None or len(self.views) == 1:
                return result
        return table_height(self.images, self.cameras, source=name, bounds=bounds, far_y=far_y)


def depth_table(view, bounds, tolerance_m=.005):
    """Dominant horizontal level in a height range, for one rectified RGB-D camera."""
    low, high = bounds
    if not np.isfinite([low, high, tolerance_m]).all() or not 0 < tolerance_m < high-low:
        raise ValueError('invalid height range or tolerance')
    if view.depth is None:
        raise ValueError('aligned depth required')
    h, w = view.depth.shape
    stride = max(1, int(np.ceil(np.sqrt(h*w/12000))))
    rc = np.mgrid[0:h:stride, 0:w:stride].reshape(2,-1).T
    depth = view.depth[rc[:,0],rc[:,1]]
    finite = np.isfinite(depth) & (depth > 0)
    rc, depth = rc[finite], depth[finite]
    z = view.camera.camera_to_world[2,3] + rays(view.camera, rc)[:,2]*depth
    inside = (z >= low) & (z <= high)
    z, rc = z[inside], rc[inside]
    unknown = dict(z=None, method='unknown', reason='insufficient_plane_consensus')
    if len(z) < 30:
        return unknown
    values = np.sort(z)
    votes = np.searchsorted(values, values+tolerance_m, side='right') - np.searchsorted(
        values, values-tolerance_m)
    level = values[votes.argmax()]
    keep = np.abs(z-level) <= tolerance_m
    if (keep.mean() < .35 or np.any(np.ptp(rc[keep], axis=0) < np.array([h,w])*.2)
            or np.max(votes[np.abs(values-level) > 3*tolerance_m], initial=0) >= .75*votes.max()):
        return unknown
    return dict(z=float(np.median(z[keep])), support=int(keep.sum()), method='depth')
