"""Advisory joint-limit prediction for a straight Cartesian segment."""
from dataclasses import dataclass
from math import ceil

import numpy as np


@dataclass(frozen=True)
class LimitRisk:
    joint_1based: int
    side: str
    fraction: float


def predict_limit(joints, lower, upper, jacobian, translation, rotation):
    """Estimate the first crossing along a commanded world-frame displacement.

    The Jacobian maps revolute joint speeds to linear then angular velocity
    at the tool in the world frame. Integrate damped least squares locally
    from the measured branch, without restarting IK in another posture.
    None means no warning, never proof of reachability or collision clearance.
    """
    q, lo, hi, dx, dw = [np.asarray(x, dtype=float) for x in
                         (joints, lower, upper, translation, rotation)]
    if (q.ndim != 1 or not q.size or lo.shape != q.shape or hi.shape != q.shape
            or dx.shape != (3,) or dw.shape != (3,) or np.any(lo >= hi)
            or not all(np.isfinite(x).all() for x in (q, lo, hi, dx, dw))):
        raise ValueError('Expected finite joint bounds, positions, and two 3D displacements')
    # Resolve at most 15 mm or 0.1 rad per sample. This is a local prediction.
    travel = max(np.linalg.norm(dx)/.015, np.linalg.norm(dw)/.1)
    if travel > 128:
        raise ValueError('Split long segments before predicting joint margins')
    steps = max(1, ceil(travel))
    # Match units using a 20 cm characteristic arm length for rotation.
    weights = np.array([1., 1., 1., .2, .2, .2])
    delta = weights * np.r_[dx, dw] / steps
    regularizer = .02**2 * np.eye(6)
    q = q.copy()
    for tick in range(1, steps+1):
        jac = np.asarray(jacobian(q), dtype=float)
        if jac.shape != (6, q.size) or not np.isfinite(jac).all():
            raise ValueError('Expected a finite 6 by n joint Jacobian')
        jac = weights[:, None] * jac
        q += jac.T @ np.linalg.solve(jac @ jac.T + regularizer, delta)
        margins = np.minimum(q-lo, hi-q)
        j = int(margins.argmin())
        if margins[j] < 0:
            return LimitRisk(j+1, 'lower' if q[j] < lo[j] else 'upper', tick/steps)
    return None
