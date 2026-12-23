"""LIBERO experiment for a lifted, upright mug grasped by its side handle."""
import numpy as np

from simpleharness.manipulation import so3
from simpleharness.manipulation.planning import PlanRejected, cloud


def lifted_cup_scene(state, views):
    """Fit a visible circular rim on the hand -X side, in grip coordinates.

    Assumes a downward hand, cup axis parallel to hand Z and a separated
    background. Use only after lifting. Return world obstacles and local spheres.
    """
    rotation = so3.measured(state.eef_quat)
    if (not .004 <= state.gripper_opening < .07 or rotation[2, 2] > -.98
            or len(views) != 1):
        raise PlanRejected("expected lifted handle grasp with downward hand")
    points = cloud(*views[0], voxel=.003)
    local = (points - state.eef_pos) @ rotation
    x, y, z = local.T
    side = (x < -.024) & (x > -.14) & (abs(y) < .08) & (z > -.045) & (z < .105)
    body = local[side]
    if len(body) < 120:
        raise PlanRejected("insufficient cup depth")
    top, bottom = body[:, 2].min(), body[:, 2].max()
    rim = body[body[:, 2] < top + .006, :2]
    if len(rim) < 24 or not .075 <= bottom-top <= .125:
        raise PlanRejected("cup height or rim unverified")
    design = np.column_stack((2*rim, np.ones(len(rim))))
    center = np.linalg.lstsq(design, (rim*rim).sum(axis=1), rcond=None)[0][:2]
    distances = np.linalg.norm(rim-center, axis=1)
    radius = distances.mean()
    if (not .03 <= radius <= .055 or distances.std() > .003
            or not -.09 <= center[0] <= -.045 or abs(center[1]) > .018
            or np.ptp(rim, axis=0).min() < 1.25*radius):
        raise PlanRejected("unverified side-handle cup rim")

    # Cover the cylinder, including the inter-sphere gaps and the two end faces.
    half = (bottom-top)/6
    envelope = np.hypot(radius+.004, half)
    spheres = [[*center, top+i*half, envelope] for i in (1, 3, 5)]
    spheres.append([0., 0., .025, .045])  # handle around the grip site
    # Segment the observed cylinder and handle, not their inflated planning
    # spheres. Keep unrelated points close to the transported volume.
    radial = np.linalg.norm(local[:, :2]-center, axis=1)
    cylinder = (radial <= radius+.004) & (z >= top-.003) & (z <= bottom+.003)
    handle = (abs(x) < .033) & (abs(y) < .013) & (z >= -.01) & (z <= .065)
    fingers = (abs(x) <= .017) & (abs(y) < state.gripper_opening/2+.027) & (z >= -.05) & (z < .014)
    # hand_vis.stl extends 66 mm along +Z from a mount 97 mm behind
    # the grip site. Include the underside and a few mm for calibration.
    palm = (abs(x) < .035) & (abs(y) < .108) & (z < -.027) & (z > -.127)
    obstacles = points[~(cylinder | handle | fingers | palm)]
    if not len(obstacles):
        raise PlanRejected("no observed obstacles after cup segmentation")
    return obstacles, np.asarray(spheres)
