"""20 Hz trajectory tracking for the fixed-base LIBERO Panda in H2.

Coordinates are grip XYZ with either H2 angles or a full orientation. Inputs
to the OSC are normalized deltas. Only proprioception is used by the tracker.
"""
from math import atan2, ceil, isfinite, sqrt

import numpy as np

from . import so3


DT = .05
LINEAR_SPEED = .23       # m/s
ANGULAR_SPEED = 1.45     # rad/s
RAMP = .22               # seconds to nominal speed
KP = 150.                # critically damped Panda OSC_POSE
OSC_SCALE = np.array([.05, .05, .05, .5, .5])
OSC_SCALE_FULL = np.r_[OSC_SCALE, .5]
LAG = np.array([.018, .14])   # position norm (m), angular norm (rad)


def _wrap(angles):
    return np.arctan2(np.sin(angles), np.cos(angles))


def _pose(raw, full=False):
    q = np.asarray(raw["robot0_eef_quat"], dtype=float)
    p = np.asarray(raw["robot0_eef_pos"], dtype=float)
    n = np.linalg.norm(q)
    if q.shape != (4,) or p.shape != (3,) or not np.isfinite(p).all() or not abs(n - 1.) <= .01:
        raise RuntimeError("invalid measured Panda pose")
    if full:
        return np.r_[p, so3.log(so3.measured(q))]
    x, y, z, w = q / n
    return np.array([*p, atan2(2*(y*z-x*w), 2*(x*x+y*y)-1),
                     atan2(2*(x*y+w*z), 1-2*(y*y+z*z))])


def _difference(a, b):
    d = a - b
    if len(d) == 6:
        # World increments act on the left. Crossing a rotation-vector branch cut
        # must not introduce an artificial 2*pi velocity.
        d[3:] = so3.log(so3.exp(a[3:]) @ so3.exp(b[3:]).T)
    else:
        d[3:] = _wrap(d[3:])
    return d


def _apply(start, delta):
    value = start + delta
    if len(value) == 6:
        value[3:] = so3.log(so3.exp(delta[3:]) @ so3.exp(start[3:]))
    return value


def _increment(a, b):
    return _difference(a, b) if len(a) == 6 else a-b


def _turn_error(vector):
    return float(np.linalg.norm(vector[3:])) if len(vector) == 6 else max(abs(vector[3:]))


def _norms(v):
    return np.array([np.linalg.norm(v[:3]), np.linalg.norm(v[3:])])


class Profile:
    """Rest-to-rest path. A common time scale keeps rotation and translation in sync."""

    def __init__(self, start, goal, speed):
        self.start = start
        self.delta = _difference(goal, start)
        # Time at cruise speed required for each component. Short moves are triangular.
        cruise = max(_norms(self.delta) / (np.array([LINEAR_SPEED, ANGULAR_SPEED]) * speed))
        self.ramp = min(RAMP, sqrt(cruise * RAMP))
        # A triangle has two full ramps and zero time at the peak speed.
        self.area = max(cruise, self.ramp)
        duration = self.area + self.ramp
        self.steps = max(1, ceil(duration / DT))
        # Stretch the schedule to whole ticks, never exceeding the requested rates.
        self.dt = duration / self.steps
        self.duration = duration

    def at(self, tick):
        if tick <= 0:
            return self.start
        if tick >= self.steps:
            return _apply(self.start, self.delta)
        t = tick * self.dt
        r = self.ramp
        if t < r:
            f = t*t / (2*r*self.area)
        elif self.duration - t < r:
            f = 1 - (self.duration-t)**2 / (2*r*self.area)
        else:
            f = (t - r/2) / self.area
        return _apply(self.start, f * self.delta)


def motion_budget_hint():
    """Cost examples from the same LIBERO reference planner used by the driver."""
    start = np.zeros(5)
    translation = np.array([.20, 0., 0., 0., 0.])
    turn = np.array([0., 0., 0., 0., np.pi/2])
    cruise = Profile(start, translation, 1.).steps
    slow = Profile(start, translation, .5).steps
    rotated = Profile(start, translation + turn, 1.).steps
    return (
        f"Plan the whole task against control_steps_left. A straight 20 cm transfer takes about {cruise} "
        f"steps at speed=1, {slow} at speed=.5, or {rotated} with a simultaneous 90-degree turn at speed=1 "
        "before settling. Each separate move ramps up and down.\n"
        "For clear travel use the default speed and combine translation and rotation only if the swept "
        "path is clear. Slow down for contact and precision. Reserve steps for release, retreat and any "
        "remaining goals. If blocked, check what moved before spending steps on a retry.\n"
    )


class FlightRejected(ValueError):
    """A blended path failed validation before any control step."""


class ThroughProfile:
    """Overlap adjacent deceleration/acceleration ramps on explicit free-space paths."""

    def __init__(self, start, points, speed, tolerance):
        self.start = start
        self.legs = []
        self.crossings = {}
        self.steps = 0
        previous = start
        for goal in points:
            leg = Profile(previous, goal, speed)
            if not leg.dt or leg.steps > 150:
                raise FlightRejected("empty or oversized flight leg")
            if self.legs:
                left = self.legs[-1][1]
                for part in (slice(3), slice(3, None)):
                    a, b = left.delta[part], leg.delta[part]
                    if a @ b < .5 * np.linalg.norm(a)*np.linalg.norm(b) - 1e-12:
                        raise FlightRejected("stop before a turn sharper than 60 degrees")
                # Equal and opposite ramp weights keep the vector speed bounded.
                # Use an even overlap so each crossing is measured on a control tick.
                half = int(min(left.ramp/left.dt, leg.ramp/leg.dt) / 2)
                while half:
                    middle = _apply(left.at(left.steps-half), _increment(leg.at(half), leg.start))
                    if np.all(_norms(_increment(middle, previous)) <= [min(.004, tolerance/2), .02]):
                        break
                    half -= 1
                if not half:
                    raise FlightRejected("waypoints too close for bounded blending")
                self.crossings[self.steps-half] = previous
                self.steps -= 2*half
            self.legs.append((self.steps, leg))
            self.steps += leg.steps
            previous = _apply(previous, leg.delta)

    def at(self, tick):
        value = self.start.copy()
        for offset, leg in self.legs:
            if tick > offset:
                value = _apply(value, _increment(leg.at(tick-offset), leg.start))
        return value


def _limit_command(delta, speed):
    # Bound the magnitude separately for translation and turn, preserving direction.
    linear, angular = np.maximum(1., _norms(delta) / (np.array([.05, .35])*speed))
    delta[:3] /= linear
    delta[3:] /= angular


def _command(path, tick, measured, velocity, mask, integral, speed):
    # Discrete reference velocity and acceleration. Use orientation increments
    # along the unwrapped short arc, including across the +/- pi boundary.
    ref = path.at(tick)
    incoming = _increment(ref, path.at(tick-1)) / DT
    outgoing = _increment(path.at(tick+1), ref) / DT
    desired = (incoming + outgoing) / 2
    accel = (outgoing - incoming) / DT
    error = _difference(ref, measured) * mask
    if tick > path.steps:
        # Integrate only small, stationary residuals. Reset on motion or contact.
        for part, scale in ((slice(3), .05), (slice(3, None), .5)):
            if np.linalg.norm(error[part]) < .3*scale and np.linalg.norm(velocity[part]) < .35*scale:
                integral[part] += .09*error[part]
                integral[part] /= max(1., np.linalg.norm(integral[part]) / (.18*scale))
            else:
                integral[part] = 0.
    feed = .85 * (2*desired / sqrt(KP) + accel / KP)
    delta = error + feed + .045*(desired-velocity) + integral
    _limit_command(delta, speed)
    correction = getattr(path, "osc_correction", None)
    if correction is not None:
        # Compensate the net command after the OSC's internal damping.
        # Reference and velocity feedback refer to the previous sample.
        damping = 2 * velocity / sqrt(KP)
        delta = correction[min(tick-1, path.steps)] @ (delta-damping) + damping
        _limit_command(delta, speed)
    return delta * mask / (OSC_SCALE_FULL if len(delta) == 6 else OSC_SCALE)


def _lagging(lag, planned, actual, tolerance):
    """Check each channel independently so turning cannot hide a blocked hand."""
    sizes = _norms(lag)
    slow = []
    for i, part in enumerate((slice(0, 3), slice(3, None))):
        # Progress along the direction needed to recover the lag, in m or rad/tick.
        direction = lag[part] / max(sizes[i], 1e-12)
        demand = max(0., float(direction @ planned[part]))
        advance = float(direction @ actual[part])
        floor = (.0002, .0015)[i]
        limit = LAG[i] if demand > floor else tolerance[i]
        # Near the boundary, count small but sustained progress. A stationary
        # hand still trips the counter, even a fraction outside tolerance.
        required = max(floor, .25*demand)
        if demand <= floor:
            required = min(floor, max(.1*floor, .1*(sizes[i] - limit)))
        # In a small 6D turn, the wrist can lead the ramp while it is still
        # moving toward the endpoint. Progress along the commanded rotation
        # then points away from the intermediate sample. Only discount this
        # bounded lead on an active ramp, never a freeze or a final error.
        if (i == 1 and len(lag) == 6 and sizes[i] <= LAG[i]
                and direction @ planned[part] < 0.
                and actual[part] @ planned[part] > .1*floor*np.linalg.norm(planned[part])):
            slow.append(False)
            continue
        slow.append(sizes[i] > limit and (advance < required or sizes[i] > 4*LAG[i]))
    return slow


def _plan(current, xyz, target_pitch, target_yaw, hand_angles, via, speed, tol, max_steps):
    """Build the same path in local preflight and from fresh driver feedback."""
    full = hand_angles is not None
    goal = current.copy()
    goal[:3] = xyz
    mask = np.array([True, True, True, target_pitch is not None, target_yaw is not None])
    for i, angle in enumerate((target_pitch, target_yaw), 3):
        if angle is not None:
            goal[i] = angle
    if full:
        mask = np.ones(6, dtype=bool)
        goal[3:] = so3.log(so3.hand(hand_angles))
    if not np.isfinite(goal).all():
        raise ValueError("non-finite trajectory goal")
    if via:
        points = []
        for waypoint in via:
            point = current.copy()
            point[mask] = waypoint
            if full:
                point[3:] = so3.log(so3.hand(waypoint[3:]))
            if not np.isfinite(point).all():
                raise ValueError("invalid waypoint")
            points.append(point)
        path = ThroughProfile(current, [*points, goal], speed, tol)
        if path.steps > max_steps:
            raise FlightRejected("flight exceeds available step budget")
    else:
        path = Profile(current, goal, speed)
    return goal, mask, path


def _speed(step_clip, pitch_step, yaw_step):
    return min(step_clip/.02, pitch_step/.08, yaw_step/.08)


def check_flight(state, target, via, options):
    """Validate against measured proprioception without touching the driver."""
    full = len(target) == 6
    current = _pose(dict(robot0_eef_pos=state.eef_pos, robot0_eef_quat=state.eef_quat), full)
    pitch, yaw = target[3:] if len(target) == 5 else (None, None)
    speed = _speed(options["step_clip"], options["pitch_step"], options["yaw_step"])
    _, _, path = _plan(current, target[:3], pitch, yaw, target[3:] if full else None,
                       via, speed, options["tol"], options.get("max_steps", 150))
    return path.steps


def track(driver, xyz, *, max_steps, target_pitch=None, target_yaw=None, gripper=-1., via=(), hand_angles=None, reference=None,
          step_clip=.02, pitch_step=.08, yaw_step=.08, tol=.012, ori_tol=.05, action_scale=.05):
    """Run inside one H2 move_pose invocation, using its cancellable, recorded step."""
    speed = _speed(step_clip, pitch_step, yaw_step)
    if (not all(isfinite(x) and x > 0 for x in (step_clip, pitch_step, yaw_step, tol, ori_tol))
            or not .1 <= speed <= 1. or action_scale != .05 or gripper not in (-1, 0, 1)
            or not 1 <= max_steps <= 150):
        raise ValueError("invalid LIBERO trajectory parameters")
    env = driver.env
    full = hand_angles is not None
    if full and (target_pitch is not None or target_yaw is not None):
        raise ValueError("cannot mix projected angles and full orientation")
    if reference is None:
        current = _pose(env.raw_obs(), full)
        goal, mask, path = _plan(current, xyz, target_pitch, target_yaw, hand_angles, via, speed, tol, max_steps)
    else:
        carrying = getattr(reference, "grasp_gap", None) is not None
        if via or gripper != (1 if carrying else -1) or not 1 <= reference.steps <= max_steps:
            raise RuntimeError("incompatible planned trajectory")
        full = True
        current = _pose(env.raw_obs(), True)
        path, mask, goal = reference, np.ones(6, dtype=bool), reference.at(reference.steps)
    crossings = []
    grip_start = (float(driver._last_obs_gripper) if via and gripper == 1
                  else getattr(reference, "grasp_gap", None))
    velocity = np.zeros_like(current)
    integral = np.zeros_like(current)
    streak = np.zeros(2, dtype=int)
    checks, tracking = [], []
    joint_stop = None
    status = None
    for used in range(max_steps + 1):
        error = abs(_difference(goal, current) * mask)
        distance = float(np.linalg.norm(error[:3]))
        angle_error = _turn_error(error)
        checks.append((used, distance, angle_error) if full else
                      (used, distance, float(error[3]), float(error[4])))
        if env.terminated or env.truncated:
            break
        if reference is not None:
            # LIBERO tracks Cartesian commands. Stop if the actual arm diverges
            # from the joint path (including a different null-space posture).
            measured = np.asarray(env.raw_obs().get("robot0_joint_pos"), dtype=float)
            expected = path.joints[min(used, path.steps)]
            if measured.shape != expected.shape or not np.isfinite(measured).all():
                raise RuntimeError("missing joint feedback for planned motion")
            if np.max(abs(measured-expected)) > (.01 if not used else .10):
                if not used:
                    raise RuntimeError("stale joint plan")
                index = int(np.argmax(abs(measured-expected)))
                joint_stop = dict(joint_1based=index+1, deviation_rad=float(measured[index]-expected[index]),
                                  limit_rad=.10, tick=used)
                status = "stalled"
                break
        if grip_start is not None and (used or reference is not None):
            gap = float(driver._last_obs_gripper)
            if not isfinite(gap) or abs(gap - grip_start) >= .004:
                status = "grip_changed"
                break
        if via and used in path.crossings:
            offset = _difference(path.crossings[used], current) * mask
            miss = float(np.linalg.norm(offset[:3]))
            crossings.append((used, miss, float(_turn_error(offset)), float(np.linalg.norm(velocity[:3]))))
            if miss > tol or _turn_error(offset) > ori_tol:
                status = "waypoint_missed"
                break
        if via and max(streak) >= 5:
            status = "stalled"
            break
        if ((not via and reference is None) or used >= path.steps) and distance <= tol and angle_error <= ori_tol:
            # Complete deceleration before returning. Settle a little more for
            # accuracy when possible, without turning a tolerance hit into a stall.
            # Avoid seeding a small body-frame correction with a moving reference.
            # Check measured velocity at the final stop, never at a fly-through waypoint.
            steady = not full or (np.linalg.norm(velocity[:3]) <= .012 and
                                  np.linalg.norm(velocity[3:]) <= .055)
            # Coupled translation and rotation can need a second settling window.
            settle_limit = 10 if full else 5
            if (used == 0 or used >= path.steps + settle_limit or
                    (used >= path.steps and steady and distance <= .004 and angle_error <= .025)):
                break
        elif max(streak) >= 5:
            status = "stalled"
            break
        if used == max_steps:
            break
        tick = used + 1
        u = _command(path, tick, current, velocity, mask, integral, speed)
        rotation = u[3:] if full else (u[3], 0., u[4])
        action = np.array([*u[:3], *rotation, gripper], dtype=np.float32)
        if not np.isfinite(action).all() or max(abs(action)) > 1.:
            raise RuntimeError("invalid OSC command")
        before = driver.recorded_frame_count()
        driver._step_env(action)
        if driver.recorded_frame_count() != before + 1:
            raise RuntimeError("missing trajectory control tick")
        previous, current = current, _pose(env.raw_obs(), full)
        actual = _difference(current, previous) * mask
        velocity = actual / DT
        lag = _difference(path.at(tick), current) * mask
        planned = _increment(path.at(tick), path.at(used))
        slow = _lagging(lag, planned, actual, (tol, ori_tol))
        streak = np.where(slow, streak + 1, 0)
        tracking.append((tick, *map(float, _norms(lag)), *map(int, streak)))
    result = dict(name="move_pose", final_eef_pos=current[:3].tolist(), final_dist_m=distance,
                  final_pitch=float(_pose(env.raw_obs())[3] if full else current[3]), steps_used=used, terminated=env.terminated,
                  truncated=env.truncated)
    info = dict(status=status, checks=checks, planned_steps=path.steps, tracking=tracking)
    if joint_stop is not None:
        info["joint_stop"] = joint_stop
    if full:
        info.update(target_pitch_yaw_roll_rad=hand_angles, orientation_error_rad=angle_error)
    if via:
        info.update(via=via, crossings=crossings)
    return result, info


def track_turn(driver, xyz, *, reference, max_steps, gaps, **kwargs):
    """One Cell move with a shared step budget and replanning between settled legs."""
    from .planning import PlanRejected
    from simpleharness.feedback.progress import estimate_holding

    used = 0
    legs = []
    while True:
        result, info = track(driver, xyz, reference=reference, max_steps=max_steps-used, **kwargs)
        count = result["steps_used"]
        legs.append(dict(start=used, steps=count, ticks=reference.steps,
                         target=reference.poses[-1].tolist()))
        if "joint_stop" in info:
            info["joint_stop"]["tick"] += used
        used += count
        if (reference.replan is None or info["status"] or result["terminated"] or result["truncated"]):
            break
        if (used >= max_steps or count < reference.steps or result["final_dist_m"] > kwargs.get("tol", .012)
                or info["orientation_error_rad"] > kwargs.get("ori_tol", .05)):
            info.update(status="stalled", turn_stop="incomplete turn segment or exhausted step budget")
            break
        if not estimate_holding(1, gaps):
            info.update(status="grip_changed", turn_stop="grasp unconfirmed between turn segments")
            break
        try:
            reference = reference.replan(driver.env.raw_obs(), max_steps-used)
        except PlanRejected as exc:
            info.update(status="stalled", turn_stop=str(exc))
            break
    result["steps_used"] = used
    result["final_dist_m"] = float(np.linalg.norm(np.subtract(xyz, result["final_eef_pos"])))
    info["turn_legs"] = legs
    info["planned_steps"] = sum(leg["ticks"] for leg in legs)
    return result, info
