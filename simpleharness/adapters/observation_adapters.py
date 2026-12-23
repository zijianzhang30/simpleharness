"""Read-only converters. Supply calibrated jaw models and measured poses in one base frame."""
from simpleharness.manipulation import Hand


def robotwin_hands(state):
    return {a: Hand(state[a]['xyz'], state[a]['gap'], state[a]['command'] <= .05)
            for a in ('left', 'right')}


def r5_hands(state, gap_from_opening, goals=None):
    """R5 public state has normalized readings. Commands must be tracked separately."""
    return {a: Hand(tcp['xyz'], gap_from_opening(a, state['opening'][a]),
                    None if goals is None or a not in goals else goals[a] <= .05)
            for a, tcp in state['tcp'].items()}


def libero_hands(state, squeezing=None):
    """SimpleHarness LIBERO RobotState already reports the opening in metres."""
    return {'arm': Hand(state.eef_pos, state.gripper_opening, squeezing)}


def dojo_hands(status, gap_estimate=None):
    """RoboDojo arm status reports applied commands, not a measured finger gap."""
    return {a: Hand(s.at, None if gap_estimate is None else gap_estimate(s.gripper, s.goal <= .05),
                    s.goal <= .05, measured=False) for a, s in status.arms.items()}


def r5_camera(path, shape):
    """Use the existing R5 quality gate. Reject a mismatched resolution or unverified fit."""
    import numpy as np
    from simpleharness.adapters.llm4robot.r5_calibration import fitted_meta
    from simpleharness.perception.geometry import Camera
    meta = fitted_meta(path, shape)
    return Camera(meta['intrinsic_matrix'],
                  np.asarray(meta['extrinsic_matrix']) @ np.diag([1., -1., -1., 1.]),
                  shape[1], shape[0])


def dojo_camera(info):
    """CameraInfo from robot.camera() on the RoboDojo host, local -Z forward."""
    import numpy as np
    from simpleharness.perception.geometry import Camera
    pose = np.eye(4)
    pose[:3, :3] = np.asarray(info.rotation) @ np.diag([1., -1., -1.])
    pose[:3, 3] = info.position
    cx, cy = info.center_px
    k = getattr(info, 'k', None)
    if k is None:
        k = [[info.focal_px, 0, cx], [0, getattr(info, 'fy_px', None) or info.focal_px, cy],
             [0, 0, 1]]
    return Camera(k, pose, info.width, info.height)
