"""20 Hz trajectory tracking for the fixed-base LIBERO Panda in H2.

Coordinates are the measured grasp point and H2's two projected angles. Inputs
to the OSC are normalized deltas. Only proprioception is used by the tracker.
"""
from math import atan2, ceil, isfinite, sqrt

import numpy as np


DT = .05
LINEAR_SPEED = .23       # m/s
ANGULAR_SPEED = 1.45     # rad/s
RAMP = .22               # seconds to nominal speed
KP = 150.                # critically damped Panda OSC_POSE
OSC_SCALE = np.array([.05, .05, .05, .5, .5])
LAG = np.array([.018, .14])   # position norm (m), angular norm (rad)


def _wrap(angles):
    return np.arctan2(np.sin(angles), np.cos(angles))


def _pose(raw):
    q = np.asarray(raw["robot0_eef_quat"], dtype=float)
    p = np.asarray(raw["robot0_eef_pos"], dtype=float)
    n = np.linalg.norm(q)
    if q.shape != (4,) or p.shape != (3,) or not np.isfinite(p).all() or not abs(n - 1.) <= .01:
        raise RuntimeError("invalid measured Panda pose")
    x, y, z, w = q / n
    return np.array([*p, atan2(2*(y*z-x*w), 2*(x*x+y*y)-1),
                     atan2(2*(x*y+w*z), 1-2*(y*y+z*z))])


def _difference(a, b):
    d = a - b
    d[3:] = _wrap(d[3:])
    return d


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
            return self.start + self.delta
        t = tick * self.dt
        r = self.ramp
        if t < r:
            f = t*t / (2*r*self.area)
        elif self.duration - t < r:
            f = 1 - (self.duration-t)**2 / (2*r*self.area)
        else:
            f = (t - r/2) / self.area
        return self.start + f * self.delta


def _command(path, tick, measured, velocity, mask, integral, speed):
    # Discrete reference velocity and acceleration. Use orientation increments
    # along the unwrapped short arc, including across the +/- pi boundary.
    ref = path.at(tick)
    incoming = (ref - path.at(tick-1)) / DT
    outgoing = (path.at(tick+1) - ref) / DT
    desired = (incoming + outgoing) / 2
    accel = (outgoing - incoming) / DT
    error = _difference(ref, measured) * mask
    if tick > path.steps:
        # Integrate only small, stationary residuals. Reset on motion or contact.
        for part, scale in ((slice(3), .05), (slice(3, 5), .5)):
            if np.linalg.norm(error[part]) < .3*scale and np.linalg.norm(velocity[part]) < .35*scale:
                integral[part] += .09*error[part]
                integral[part] /= max(1., np.linalg.norm(integral[part]) / (.18*scale))
            else:
                integral[part] = 0.
    feed = .85 * (2*desired / sqrt(KP) + accel / KP)
    delta = error + feed + .045*(desired-velocity) + integral
    # Bound the magnitude separately for translation and turn, preserving direction.
    linear, angular = np.maximum(1., _norms(delta) / (np.array([.05, .35])*speed))
    delta[:3] /= linear
    delta[3:] /= angular
    return delta * mask / OSC_SCALE


def _lagging(lag, planned, actual, tolerance):
    """Check each channel independently so turning cannot hide a blocked hand."""
    sizes = _norms(lag)
    slow = []
    for i, part in enumerate((slice(0, 3), slice(3, 5))):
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
        slow.append(sizes[i] > limit and (advance < required or sizes[i] > 4*LAG[i]))
    return slow


def track(driver, xyz, *, max_steps, target_pitch=None, target_yaw=None, gripper=-1.,
          step_clip=.02, pitch_step=.08, yaw_step=.08, tol=.012, ori_tol=.05, action_scale=.05):
    """Run inside one H2 move_pose invocation, using its cancellable, recorded step."""
    speed = min(step_clip/.02, pitch_step/.08, yaw_step/.08)
    if (not all(isfinite(x) and x > 0 for x in (step_clip, pitch_step, yaw_step, tol, ori_tol))
            or not .1 <= speed <= 1. or action_scale != .05 or gripper not in (-1, 1)
            or not 1 <= max_steps <= 150):
        raise ValueError("invalid LIBERO trajectory parameters")
    env = driver.env
    current = _pose(env.raw_obs())
    goal = current.copy()
    goal[:3] = xyz
    mask = np.array([True, True, True, target_pitch is not None, target_yaw is not None])
    for i, angle in enumerate((target_pitch, target_yaw), 3):
        if angle is not None:
            goal[i] = angle
    if not np.isfinite(goal).all():
        raise ValueError("non-finite trajectory goal")
    path = Profile(current, goal, speed)
    velocity = np.zeros(5)
    integral = np.zeros(5)
    streak = np.zeros(2, dtype=int)
    checks, tracking = [], []
    status = None
    for used in range(max_steps + 1):
        error = abs(_difference(goal, current) * mask)
        distance = float(np.linalg.norm(error[:3]))
        checks.append((used, distance, float(error[3]), float(error[4])))
        if env.terminated or env.truncated:
            break
        if distance <= tol and max(error[3:]) <= ori_tol:
            # Complete deceleration before returning. Settle a little more for
            # accuracy when possible, without turning a tolerance hit into a stall.
            if (used == 0 or used >= path.steps + 5 or
                    (used >= path.steps and distance <= .004 and max(error[3:]) <= .025)):
                break
        elif max(streak) >= 5:
            status = "stalled"
            break
        if used == max_steps:
            break
        tick = used + 1
        u = _command(path, tick, current, velocity, mask, integral, speed)
        action = np.array([*u[:3], u[3], 0., u[4], gripper], dtype=np.float32)
        if not np.isfinite(action).all() or max(abs(action)) > 1.:
            raise RuntimeError("invalid OSC command")
        before = driver.recorded_frame_count()
        driver._step_env(action)
        if driver.recorded_frame_count() != before + 1:
            raise RuntimeError("missing trajectory control tick")
        previous, current = current, _pose(env.raw_obs())
        actual = _difference(current, previous) * mask
        velocity = actual / DT
        lag = _difference(path.at(tick), current) * mask
        planned = path.at(tick) - path.at(used)
        slow = _lagging(lag, planned, actual, (tol, ori_tol))
        streak = np.where(slow, streak + 1, 0)
        tracking.append((tick, *map(float, _norms(lag)), *map(int, streak)))
    result = dict(name="move_pose", final_eef_pos=current[:3].tolist(), final_dist_m=distance,
                  final_pitch=float(current[3]), steps_used=used, terminated=env.terminated,
                  truncated=env.truncated)
    return result, dict(status=status, checks=checks, planned_steps=path.steps, tracking=tracking)
