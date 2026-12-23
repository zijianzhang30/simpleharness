"""LIBERO adapter. Convert a joint plan into full hand references for the OSC."""
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Callable
import numpy as np

from simpleharness.manipulation import so3
from .panda import PandaReach, _forward, _HIGH, _LOW
from simpleharness.manipulation.planning import PlanRejected, check_payload, cloud
from .cup import lifted_cup_scene
from simpleharness.manipulation.payload import check_goal_visibility, estimate_payload, fuse_payload
from simpleharness.manipulation.trajectory import ANGULAR_SPEED, DT, LINEAR_SPEED


@dataclass
class Reference:
    joints: np.ndarray
    poses: np.ndarray
    grasp_gap: float | None = None
    spheres: np.ndarray | None = None
    sample_count: int = 0
    support: float | None = None
    wrist_count: int = 0
    samples: np.ndarray | None = None
    replan: Callable | None = None
    leg_count: int = 1
    osc_correction: np.ndarray | None = None

    @property
    def steps(self):
        return len(self.joints)-1

    def at(self, tick):
        return self.poses[min(max(tick, 0), self.steps)]


def upright_turn(state, target):
    """Split large downward 5D turns while keeping the unspecified tilt upright."""
    if (len(target) != 5 or abs(target[3]) > 1e-6 or state.joint_pos is None or len(state.joint_pos) != 7
            or so3.measured(state.eef_quat)[2, 2] > -np.cos(.05)):
        return ()
    yaw = state.eef_yaw
    angle = (target[4] - yaw + np.pi) % (2*np.pi) - np.pi
    if abs(angle) <= np.pi/2:
        return ()
    # Near a half turn, wrapping by a few milliradians can wind the final
    # joint into its stop. A downward hand turns opposite to joint seven.
    other = angle - np.copysign(2*np.pi, angle)
    wrist = state.joint_pos[-1]
    if (abs(other) <= 3.2 and not _LOW[-1] <= wrist-angle <= _HIGH[-1]
            and _LOW[-1] <= wrist-other <= _HIGH[-1]):
        angle = other
    n = int(np.ceil(abs(angle)/.8))
    return [(*((1-f)*np.asarray(state.eef_pos) + f*np.asarray(target[:3])),
             0., yaw + f*angle, 0.) for f in np.arange(1, n+1)/n]


def _retraction_correction(joints, rotation):
    """Approximate coupling between the Panda OSC translation and rotation channels."""
    # A diagonal inertia approximation keeps this independent of simulator
    # dynamics. The OSC controls each channel separately. For M = J H^-1 J^T
    # and B its block diagonal, approximate the inverse of M B^-1. Regularize
    # towards identity so weak directions near extension stay bounded.
    inertia = np.array([2., 2., 1., 1., .2, .2, .1])
    correction = []
    for q in joints:
        p, _, axes, pivots = _forward(q)
        jac = np.vstack((rotation @ np.cross(axes, p-pivots).T, rotation @ axes.T))
        matrix = (jac / inertia) @ jac.T
        block = matrix.copy()
        block[:3, 3:] = block[3:, :3] = 0.
        try:
            correction.append(1.1 * np.linalg.solve(matrix + .1*block, block).T)
        except np.linalg.LinAlgError as exc:
            raise PlanRejected("singular Panda retraction") from exc
    if not np.isfinite(correction).all():
        raise PlanRejected("invalid Panda retraction")
    return np.asarray(correction)


class PandaPlanner:
    def __init__(self, solver, *, keep_in_view=False, split_turns=False, compensate_retraction=False):
        self.compensate_retraction = compensate_retraction
        self.split_turns = split_turns
        self.keep_in_view = keep_in_view
        self.solver = solver
        self.ik = PandaReach()

    def plan(self, state, target, speed, budget, views, *, carrying=False, grasp=None, history=None):
        if not carrying and not .07 <= state.gripper_opening <= .082:
            raise PlanRejected("Panda gripper not confirmed open")
        # A three-vector preserves the measured hand orientation. For 5D targets
        # the Panda IK constrains pitch and yaw and selects the remaining angle.
        translation = len(target) == 3
        if translation:
            target = (*target, *so3.angles(so3.measured(state.eef_quat)))
        spheres = None
        payload = None
        if carrying and grasp is not None:
            payload = estimate_payload(grasp, state, views)
            payload = fuse_payload(payload, history, state.gripper_opening)
            scene, spheres = payload.obstacles, payload.spheres
        elif carrying:
            scene, spheres = lifted_cup_scene(state, views)
        else:
            scene = np.concatenate([cloud(cam, depth) for cam, depth in views])
        turns = upright_turn(state, target) if self.split_turns and payload is not None else ()
        camera = views[0][0] if self.keep_in_view and payload is not None else None

        def solve(current, end, remaining):
            return self._solve(current, end, speed, remaining, scene, spheres, payload, camera,
                               self.compensate_retraction and translation and payload is not None)

        if not turns:
            return solve(state, target, budget)

        # Check the full goal and direct plan before any dispatch. Within this
        # single move retain the same observed scene and original jaw baseline.
        solve(state, turns[-1], budget)
        # Reserve at least the nominal speed-limited travel of future legs.
        differences = np.diff(np.asarray(turns), axis=0)
        travel = np.maximum(np.linalg.norm(differences[:, :3], axis=1)/LINEAR_SPEED,
                            np.abs(differences[:, 4])/ANGULAR_SPEED)
        minimum = np.ceil(travel/(DT*speed)).astype(int)

        def leg(index, current, remaining):
            ref = solve(current, turns[index], remaining)
            if index+1 < len(turns):
                ref.leg_count = len(turns)-index
                if ref.steps + minimum[index:].sum() > remaining:
                    raise PlanRejected("insufficient steps for remaining turn")

                def advance(raw, left):
                    measured = SimpleNamespace(joint_pos=raw["robot0_joint_pos"],
                                               eef_pos=raw["robot0_eef_pos"],
                                               eef_quat=raw["robot0_eef_quat"],
                                               gripper_opening=state.gripper_opening)
                    return leg(index+1, measured, left)
                ref.replan = advance
            return ref

        return leg(0, state, budget)

    def _solve(self, state, target, speed, budget, scene, spheres, payload, camera, compensate=False):
        status, goal = self.ik.solve(state, target, .001)
        if status != "verified":
            raise PlanRejected(status)
        start = np.asarray(state.joint_pos)
        origin, rotation = self.ik.base
        if camera is not None:
            pos, hand, _, _ = _forward(goal)
            check_goal_visibility(camera, payload.samples, origin + rotation @ pos, rotation @ hand)
        carrying = spheres is not None
        obstacles = (scene-origin) @ rotation
        if carrying:
            plan = self.solver.plan(start, goal, obstacles, hand_spheres(spheres))
        else:
            plan = self.solver.plan(start, goal, obstacles)
        joints = plan.validate(start, goal, _LOW, _HIGH)
        # Use the starting elbow angle and direction of travel. Requiring a
        # crossing of one angle misses subsequent legs of a split retraction.
        retract = compensate and joints[0, 3] > -1.3 and joints[-1, 3] < joints[0, 3]
        if retract:
            # Leave feedback authority for the coupled channels. Retime
            # before checking the step budget and sweeping the sampled path.
            speed = min(speed, .5)

        def fk(q):
            pos, hand, _, _ = _forward(q)
            return np.r_[origin + rotation @ pos, so3.log(rotation @ hand)]

        raw = np.array([fk(q) for q in joints])
        linear = np.linalg.norm(np.diff(raw[:, :3], axis=0), axis=1)
        angles = [np.linalg.norm(so3.log(so3.exp(b[3:]) @ so3.exp(a[3:]).T))
                  for a, b in zip(raw, raw[1:])]
        # Uniformly slow the entire plan, preserving its timing and endpoints.
        dt = max(plan.dt, linear.max()/LINEAR_SPEED, max(angles)/ANGULAR_SPEED) / speed
        ticks = int(np.ceil((len(joints)-1)*dt/DT))
        if ticks > budget:
            raise PlanRejected("trajectory exceeds available steps")
        times = np.linspace(0, len(joints)-1, ticks+1)
        sampled = np.column_stack([np.interp(times, np.arange(len(joints)), col) for col in joints.T])
        poses = np.array([fk(q) for q in sampled])
        if np.linalg.norm(poses[-1, :3]-target[:3]) > .002:
            raise PlanRejected("planned endpoint misses target")
        if carrying:
            # Check both the solver path and the resampled OSC references.
            for path in (raw, poses):
                transforms = np.repeat(np.eye(4)[None], len(path), axis=0)
                transforms[:, :3, :3] = [so3.exp(row[3:]) for row in path]
                transforms[:, :3, 3] = path[:, :3]
                check_payload(scene, transforms, spheres)
            return Reference(sampled, poses, state.gripper_opening, spheres,
                             len(payload.samples) if payload else 0, payload.support if payload else None,
                             payload.wrist_count if payload else 0, payload.samples if payload else None,
                             osc_correction=_retraction_correction(sampled, rotation) if retract else None)
        return Reference(sampled, poses)


def hand_spheres(spheres, padding=.015):
    """Grip site in LIBERO to cuRobo's URDF panda_hand, with scene padding."""
    from .panda import _HAND
    # MJCF and URDF use slightly different final fixed transforms.
    result = spheres.copy()
    result[:, :3] = spheres[:, :3] @ _HAND.T @ so3.exp((0, 0, -np.pi/4))
    result[:, 2] += .2035 - .107
    result[:, 3] += padding
    return result
