"""Read-only Panda feedback from measured states and the existing servo trace."""

from dataclasses import dataclass
from math import atan2, cos, sin

from simpleharness.adapters.libero.panda import _HIGH, _LOW
from simpleharness.manipulation import so3


@dataclass(frozen=True, slots=True)
class Diagnosis:
    remaining_xyz_m: tuple
    remaining_pitch_yaw_rad: tuple | None
    nearest_joint_1based: int | None
    limit_side: str | None
    margin_rad: float | None
    recent_ticks: int
    xyz_gain_m: float | None
    angle_gain_rad: float | None
    slow_channels: tuple
    possible_slip: bool
    remaining_rotvec_world_rad: tuple | None = None


def diagnose(t, frames, history, progress):
    """Signed target minus actual. Positive gain means the servo error decreased."""
    end = frames[t.after].state
    xyz = tuple(round(x - y, 5) for x, y in zip(t.target, end.eef_pos))
    angles = None
    if len(t.target) == 5:
        angles = tuple(round(atan2(sin(a-b), cos(a-b)), 5)
                       for a, b in zip(t.target[3:], (end.eef_pitch, end.eef_yaw)))
    margin = joint = side = None
    if end.joint_pos is not None and len(end.joint_pos) == len(_LOW):
        margin, joint, side = min((round(float(distance), 5), i, label)
                                  for i, (q, lo, hi) in enumerate(zip(end.joint_pos, _LOW, _HIGH), 1)
                                  for label, distance in (("lower", q-lo), ("upper", hi-q)))
    checks = (progress or {}).get("checks", ())
    tracking = (progress or {}).get("tracking", ())
    ticks, xyz_gain, angle_gain = 0, None, None
    if len(checks) >= 2:
        last = checks[-1]
        start = next((row for row in reversed(checks[:-1]) if row[0] <= last[0]-5), checks[0])
        ticks = last[0] - start[0]
        xyz_gain = round(float(start[1] - last[1]), 5)
        if angles is not None or len(t.target) == 6:
            angle_gain = round(float(max(start[2:]) - max(last[2:])), 5)
    slow = ()
    if t.status == "stalled" and tracking:
        slow = tuple(k for k, streak in zip(("translation", "rotation"), tracking[-1][3:]) if streak >= 5)
    # Compare only consecutive endpoints under a maintained close command.
    prev = history[-1] if history else None
    gap = frames[t.before].state.gripper_opening
    slip = bool(prev and prev.after == t.before and prev.gripper_command == t.gripper_command == 1
                and getattr(prev, "holding", None) is True and t.steps and gap-end.gripper_opening >= .004)
    rotation = tuple(map(float, so3.residual(t.target, end))) if len(t.target) == 6 else None
    return Diagnosis(xyz, angles, joint, side, margin, ticks, xyz_gain, angle_gain, slow, slip, rotation)


DIAGNOSIS_HINT = """
For gripper actions or missing feedback, t.diagnostic is None. For measured moves it
reports signed target minus actual XYZ (m)
and requested pitch/yaw residuals (rad), the nearest joint limit and margin (rad). Positive
xyz_gain_m and angle_gain_rad mean shrinking errors over recent_ticks. slow_channels are
tracking observations. possible_slip is a narrowing gap while holding. Confirm with RGB."""


EMBODIMENT_HINT = """
The arm, wrist, fingers and any payload all need clearance along the path. A reachable endpoint
can still have an obstructed approach. Rotation changes the space swept by the hand and payload.
A closed command alone cannot confirm a grasp. Compare the gap and whether the object moves with
the hand. Contact may move the scene, making earlier positions stale. Before repeating a stalled
motion, check which error changed and whether approach direction, posture or clearance must change."""


MEMORY_HINT = """
On low progress, interaction_memory compares recent attempts and labels the saved RGB views.
Check the current views for changes. Earlier wrist views show past geometry and may be stale.
If occluded, use a clear part of the normal approach to obtain another wrist view when safe."""
