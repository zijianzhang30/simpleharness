"""Short Cartesian contact paths and measured progress, in world metres."""
from math import acos, ceil, radians

import numpy as np

from .primitives import xyz


def slide(start, delta):
    """A single bounded push or pull, leaving finger commands untouched."""
    displacement = xyz(delta)
    if not .02 <= np.linalg.norm(displacement) <= .20:
        raise ValueError('Slide length must be 0.02 to 0.20 m')
    return [(xyz(start) + displacement).tolist()]


def swing(start, hinge_xy, degrees):
    """Sample a vertical-axis hinge around the measured contact, keeping hand attitude."""
    start = xyz(start)
    center = np.asarray(hinge_xy, dtype=float)
    if center.shape != (2,) or not np.isfinite(center).all():
        raise ValueError('Expected finite hinge XY')
    if type(degrees) not in (float, int) or not 1 <= abs(degrees) <= 90:
        raise ValueError('Use a signed angle of 1 to 90 degrees')
    angle = radians(degrees)
    x,y = start[:2] - center
    radius = np.hypot(x,y)
    if not .03 <= radius <= .60 or not .01 <= radius * abs(angle) <= .25:
        raise ValueError('Check hinge and split arc into 0.01 to 0.25 m sweeps')
    # Bound each chord's radial departure from the circle to 2 mm.
    n = max(2, ceil(abs(angle) / (2 * acos(1 - .002/radius))))
    if n > 8:
        raise ValueError('Split arc into smaller sweeps')
    a = np.linspace(0., angle, n+1)[1:]
    c,s = np.cos(a), np.sin(a)
    return np.column_stack((center[0] + x*c-y*s, center[1]+x*s+y*c,
                            np.full(n,start[2]))).tolist()


def progress(start, end, target):
    """Project actual hand motion onto the planned line. Never infer object motion."""
    wanted, moved = xyz(target)-xyz(start), xyz(end)-xyz(start)
    distance = np.linalg.norm(wanted)
    if distance < 1e-6:
        return dict(advance_m=0., lateral_m=float(np.linalg.norm(moved)), retreat_xyz=None)
    direction = wanted/distance
    advance = float(moved @ direction)
    lateral = float(np.linalg.norm(moved - advance*direction))
    retreat = None
    if advance >= .018 and lateral <= .008:
        length = np.linalg.norm(moved)
        retreat = (xyz(end) - moved * min(1., .03/length)).tolist()
    return dict(advance_m=round(advance,5), lateral_m=round(lateral,5), retreat_xyz=retreat)
