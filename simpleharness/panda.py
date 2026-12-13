"""LIBERO Panda endpoint check. Only joint readings and rigid robot geometry are used."""

from math import atan2, cos, dist, sin

import numpy as np


# robosuite Panda joint origins, fixed quarter turns about x, and hinge limits (m, rad).
# The last offset reaches the grip site. H2 reports the hand body's orientation.
_ORIGINS = np.array([(0, 0, .333), (0, 0, 0), (0, -.316, 0), (.0825, 0, 0),
                     (-.0825, .384, 0), (0, 0, 0), (.088, 0, 0)])
_TURNS = (0, -1, 1, 1, -1, 1, 1)
_LOW = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -.0175, -2.8973])
_HIGH = np.array([2.8973, 1.7628, 2.8973, -.0698, 2.8973, 3.7525, 2.8973])
_REACH = sum(np.linalg.norm(_ORIGINS[1:], axis=1)) + .2035


def _rotation(q):
    x, y, z, w = np.array(q) / np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


_HAND = _rotation((0, 0, -.383, .924))


def _forward(q):
    """Return grip position, hand frame and the seven world hinge axes and pivots."""
    r, p = np.eye(3), np.zeros(3)
    axes, pivots = [], []
    for origin, turn, angle in zip(_ORIGINS, _TURNS, q):
        p = p + r @ origin
        if turn:
            r = r @ ((1, 0, 0), (0, 0, -turn), (0, turn, 0))
        axes.append(r[:, 2])
        pivots.append(p)
        c, s = cos(angle), sin(angle)
        r = r @ ((c, -s, 0), (s, c, 0), (0, 0, 1))
    return p + .2035*r[:, 2], r @ _HAND, np.array(axes), np.array(pivots)


def _task(q, base, target):
    p, r, axes, pivots = _forward(q)
    xyz, rot = base
    error = np.asarray(target[:3]) - (xyz + rot @ p)
    jac = np.cross(axes, p-pivots) @ rot.T
    if len(target) == 3:
        return error, jac.T
    # Differentiate the two atan2 readings used by the H2 pose servo.
    r = rot @ r
    axes = axes @ rot.T
    angles, gradients = [], []
    for column, axis, sign in ((2, 2, -1), (0, 0, 1)):
        u, v = sign*r[axis, column], r[1, column]
        dr = np.cross(axes, r[:, column])
        angles.append(atan2(v, u))
        gradients.append((u*dr[:, 1] - v*sign*dr[:, axis]) / max(u*u+v*v, 1e-8))
    diff = np.asarray(target[3:]) - angles
    return (np.r_[error, .1*np.arctan2(np.sin(diff), np.cos(diff))],
            np.vstack((jac.T, .1*np.array(gradients))))


class PandaReach:
    """Check for a joint-limited IK witness. Failure to converge is inconclusive."""

    def __init__(self):
        self.base = None

    def __call__(self, state, target, tolerance):
        if state.joint_pos is None or len(state.joint_pos) != 7:
            return "ik_unverified"
        q = np.asarray(state.joint_pos, dtype=float)
        if not np.isfinite(q).all() or np.any(q < _LOW-.01) or np.any(q > _HIGH+.01):
            return "ik_unverified"
        p, r, _, _ = _forward(q)
        observed = _rotation(state.eef_quat)
        if self.base is None:
            rot = observed @ r.T
            self.base = np.asarray(state.eef_pos) - rot @ p, rot
        xyz, rot = self.base
        if (dist(xyz + rot @ p, state.eef_pos) > .01 or np.linalg.norm(rot @ r - observed) > .06):
            return "ik_unverified"
        if dist(xyz + rot @ _ORIGINS[0], target[:3]) > _REACH + tolerance:
            return "unreachable"
        # Starting near the current posture also avoids discontinuities across angle wraps.
        for seed in (q, (_LOW + _HIGH) / 2):
            current = np.clip(seed, _LOW, _HIGH)
            for _ in range(48):
                error, jac = _task(current, self.base, target)
                if np.linalg.norm(error[:3]) <= tolerance and np.all(np.abs(error[3:]) <= .005):
                    return "verified"
                step = jac.T @ np.linalg.solve(jac @ jac.T + .0004*np.eye(len(error)), error)
                current = np.clip(current + step / max(1., np.max(abs(step))/.2), _LOW, _HIGH)
        return "ik_unverified"
