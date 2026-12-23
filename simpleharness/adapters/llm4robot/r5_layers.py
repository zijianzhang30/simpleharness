"""Read-only visibility diagnostic for stacked planar objects, in world metres."""
import numpy as np


def visible_layers(xyz, center_xy, radius, top_z, lower_z, tolerance=.0014, cell=.003):
    """Return approximate visible XY areas (top, lower) in m², without filling holes.

    Count each occupied grid cell once within each slab. Keep the same cell size,
    view and object selection across calls. Seeing more of the lower layer can
    indicate slip or viewpoint change. This does not measure physical support.
    """
    p = np.asarray(xyz)
    center = np.asarray(center_xy)
    if p.ndim not in (2, 3) or p.shape[-1] != 3 or center.shape != (2,):
        raise ValueError('expected Nx3 or HxWx3 points and an XY center')
    if not np.isfinite([*center, radius, top_z, lower_z, tolerance, cell]).all():
        raise ValueError('expected finite parameters')
    if min(radius, tolerance, cell) <= 0 or top_z-lower_z <= 2*tolerance:
        raise ValueError('expected positive scales and disjoint height slabs')
    p = p.reshape(-1, 3)
    top = np.abs(p[:, 2]-top_z) <= tolerance
    lower = np.abs(p[:, 2]-lower_z) <= tolerance

    def area(mask):
        xy = p[mask, :2]
        xy = xy[np.isfinite(xy).all(axis=1)]
        xy = xy[np.sum((xy-center)**2, axis=1) <= radius**2]
        occupied = np.unique(np.floor(xy/cell), axis=0)
        return len(occupied)*cell**2

    return area(top), area(lower)
