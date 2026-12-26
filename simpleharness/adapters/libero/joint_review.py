"""Estimate joint-limit risk using only measured Panda state and a requested pose."""
import numpy as np

from simpleharness.manipulation import so3
from simpleharness.manipulation.joint_margin import predict_limit
from .panda import _forward, _LOW, _HIGH


def straight_segment_risk(state, target):
    """For XYZ, approximate a fixed hand orientation. Skip partial angle targets."""
    if len(target) not in (3, 6) or state.joint_pos is None:
        return None
    q = np.asarray(state.joint_pos, dtype=float)
    if q.shape != (7,) or not np.isfinite(q).all():
        return None
    _, hand, _, _ = _forward(q)
    base = so3.measured(state.eef_quat) @ hand.T

    def jacobian(joints):
        grip, _, axes, pivots = _forward(joints)
        return np.vstack((base @ np.cross(axes, grip-pivots).T, base @ axes.T))

    shift = np.subtract(target[:3], state.eef_pos)
    turn = so3.residual(target, state) if len(target)==6 else np.zeros(3)
    return predict_limit(q, _LOW, _HIGH, jacobian, shift, turn)
