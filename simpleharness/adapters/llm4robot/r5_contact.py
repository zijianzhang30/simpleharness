"""Compatibility bindings for the original R5 contact tools."""
import numpy as np
if __package__:
    from .r5_kinematics import Reach, forward, matrix, orient, quaternion, rotation, ry, rz, solutions, unit
else:
    from r5_kinematics import Reach, forward, matrix, orient, quaternion, rotation, ry, rz, solutions, unit


def rectangle(points):
    """Fit a visible planar patch in XY. Angle is modulo 180, long side first."""
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] not in (2, 3):
        raise ValueError('expected masked Nx2 or Nx3 points')
    xy = points[np.isfinite(points).all(axis=1), :2]
    if len(xy) < 20:
        raise ValueError('too few valid points')
    sample = xy[::max(1, len(xy)//3000)]
    def fit(angle):
        axes = rz(np.deg2rad(angle))[:2,:2]
        lo, hi = np.percentile(sample @ axes, [1, 99], axis=0)
        dims = hi-lo
        return dims.prod(), axes@((hi+lo)/2), dims, angle
    best = min(map(fit, range(0,90,3)), key=lambda x: x[0])[3]
    _, center, dims, angle = min(map(fit, best+np.arange(-3,3.1,.25)), key=lambda x: x[0])
    if dims[0]<dims[1]:
        dims, angle = dims[::-1], angle+90.
    return center, dims, angle%180


def bind_contact(robo):
    robo.rectangle = rectangle
    robo.reach = lambda arm: Reach(robo.state(),arm)
    robo.orient = orient
    robo.axes = matrix
    def pair(center, deg, shift=(0.,0.)):
        state = robo.state()
        targets = []
        for arm in ('left','right'):
            reach = Reach(state,arm)
            p,q = reach.arc(np.r_[center,0.], [0,0,1], deg, spin=False)
            p[:2] += shift
            if reach.check(p,q) is None:
                raise ValueError(f'{arm} has no preview IK for this endpoint; no action sent')
            targets.append((p,q))
        return robo.sync(*targets)
    robo.pair = pair
