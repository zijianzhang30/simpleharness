"""Progress checks for a fixed target and the H2 LIBERO integration."""

from collections import deque
from functools import wraps
from math import atan2, cos, dist, isfinite, sin, sqrt


WINDOW = 10
PATIENCE = 4
FRACTION = .05
GAIN_CAPS = (.002, .01, .01)  # metres, pitch radians, yaw radians
GRIP_LIMIT = 20
GAP_WINDOW = 3
SETTLE_SPREAD = .0005  # metres, tighter than the in-motion holding estimate
PANDA_OPEN_GAP = .070  # metres, same threshold as the open-jaw holding estimate


def _errors(raw, xyz, pitch, yaw):
    """Use the same world axes and xyzw convention as H2's pitch/yaw servo."""
    position = dist(xyz, raw["robot0_eef_pos"])
    x, y, z, w = raw["robot0_eef_quat"]
    norm = sqrt(x*x + y*y + z*z + w*w)
    if not isfinite(position) or not isfinite(norm) or abs(norm - 1) > .01:
        raise RuntimeError("invalid measured pose in progress check")
    x, y, z, w = (float(v) / norm for v in (x, y, z, w))
    tilt = atan2(2*(y*z - x*w), 2*(x*x + y*y) - 1)
    heading = atan2(2*(x*y + w*z), 1 - 2*(y*y + z*z))

    def gap(target, angle):
        if target is None:
            return 0.
        return abs(atan2(sin(target - angle), cos(target - angle)))

    return position, gap(pitch, tilt), gap(yaw, heading)


class StallDetector:
    """Per-target classifier. The backend owns sampling, stopping and confirmation."""

    def __init__(self, *, tolerances, gain_caps, fraction, patience):
        self.tolerances = tuple(tolerances)
        self.gain_caps = tuple(gain_caps)
        if (not self.tolerances or len(self.gain_caps) != len(self.tolerances)
                or not all(isfinite(v) and v > 0 for v in self.tolerances + self.gain_caps)
                or not 0 < fraction <= 1 or type(patience) is not int or patience < 1):
            raise ValueError("invalid progress settings")
        self.fraction, self.patience = fraction, patience
        self.previous = None
        self.slow = 0

    def sample(self, errors):
        """Supply fresh absolute errors at a fixed interval, starting before motion."""
        current = tuple(errors)
        if len(current) != len(self.tolerances) or not all(isfinite(v) and v >= 0 for v in current):
            raise ValueError("invalid measured errors")
        previous, self.previous = self.previous, current
        if all(v <= tol for v, tol in zip(current, self.tolerances)):
            self.slow = 0
            return "reached"
        if previous is not None:
            # Credit slow convergence near tolerance on any requested component.
            improving = any(a > tol and a - b >= min(cap, self.fraction * (a - tol))
                            for a, b, tol, cap in zip(previous, current, self.tolerances, self.gain_caps))
            self.slow = 0 if improving else self.slow + 1
        return "stalled" if self.slow >= self.patience else "moving"


class WindowProgress:
    """Only new best errors count as progress. Repeated oscillation cannot reset patience."""

    def __init__(self, tolerances):
        self.tolerances = tolerances
        self.best = None
        self.slow = 0
        self.history = deque(maxlen=5)

    def sample(self, errors):
        if len(errors) != 3 or not all(isfinite(x) and x >= 0 for x in errors):
            raise ValueError("invalid measured errors")
        if all(x <= tol for x, tol in zip(errors, self.tolerances)):
            return "reached"
        self.history.append(errors)
        if self.best is None:
            self.best = list(errors)
            return "moving"
        improved = False
        for i, (x, tol, floor, cap) in enumerate(zip(errors, self.tolerances,
                                                     (.00005, .0005, .0005), (.001, .005, .005))):
            previous = self.best[i]
            gain = min(cap, max(floor, .025 * (previous - tol)))
            if previous > tol and (x <= tol or previous - x >= gain):
                improved = True
            self.best[i] = min(previous, x)
        self.slow = 0 if improved else self.slow + 1
        if self.slow < 4:
            return "moving"
        # Allow up to the original 40 steps when there is still net progress
        # over 20 steps, even if no individual window passed the rate test.
        drifting = any(old > tol and old - x >= floor for old, x, tol, floor in
                       zip(self.history[0], errors, self.tolerances, (.0015, .01, .01)))
        return "moving" if drifting and self.slow < 8 else "stalled"


def stable_gap(gaps, spread=.001):
    return (len(gaps) >= GAP_WINDOW and all(isfinite(g) and 0 <= g <= .085 for g in gaps)
            and max(gaps) - min(gaps) <= spread)


def gripper_settled(samples, *, require_open=False):
    window = samples[-GAP_WINDOW:]
    # The first few readings after a reversal can still be the old grasp width.
    return (stable_gap(window, SETTLE_SPREAD)
            and (not require_open or min(window) >= PANDA_OPEN_GAP))


def estimate_holding(command, gaps):
    """Panda-only finger gap heuristic. A stable obstruction can also be a fixture."""
    if not stable_gap(gaps):
        return None
    if command == -1:
        return False if min(gaps) >= PANDA_OPEN_GAP else None
    if max(gaps) <= .003:
        return False
    if min(gaps) >= .004 and max(gaps) <= .07:
        return True
    return None


class GripperMonitor:
    """Run bounded single ticks inside one H2 set_gripper call and one ledger entry."""

    def __init__(self, primitives, *, confirm_open=False, aperture_control=False):
        original = primitives.set_gripper
        if getattr(original, "_gap_checked", False):
            raise ValueError("gripper monitor already installed")
        self.samples = None
        self.confirm_open = confirm_open
        # LIBERO reset settles with the hand open. Track issued increments, not
        # finger width, which can be held back by an object during a squeeze.
        self.aperture_control = aperture_control
        self.open_ticks = 10
        self.pulses = []

        @wraps(original)
        def monitored(driver, *, gripper=-1., steps=5):
            if self.samples is None:
                return original(driver, gripper=gripper, steps=steps)
            if not driver._recording:
                raise RuntimeError("gripper monitor requires H2 per-step recording")
            if steps < 1:
                raise ValueError("gripper steps must be positive")
            for _ in range(min(steps, GRIP_LIMIT)):
                before = driver.recorded_frame_count()
                pulse = gripper
                if self.aperture_control:
                    target = round(5 * (1 - gripper))
                    pulse = max(-1, min(1, self.open_ticks - target))
                result = original(driver, gripper=pulse, steps=1)
                if driver.recorded_frame_count() != before + 1:
                    raise RuntimeError("missing gripper control tick")
                if self.aperture_control:
                    self.open_ticks -= pulse
                    self.pulses.append(pulse)
                gap = float(driver._last_obs_gripper)
                if not isfinite(gap) or not 0 <= gap <= .085:
                    raise RuntimeError("invalid measured gripper opening")
                self.samples.append(gap)
                # H2's typed receipt drops custom status and interruption fields.
                if result.get("error") or result.get("interrupted") or result.get("status"):
                    raise RuntimeError("gripper control interrupted")
                if (result.get("terminated") or result.get("truncated")
                        or self.settled(gripper, self.samples)):
                    break
            return dict(result, steps=len(self.samples))

        monitored._gap_checked = True
        primitives.set_gripper = monitored

    def settled(self, command, samples):
        if self.aperture_control:
            if (self.open_ticks != round(5 * (1 - command)) or
                    self.pulses[-GAP_WINDOW:] != [0] * GAP_WINDOW):
                return False
        return gripper_settled(samples, require_open=self.confirm_open and command == -1)

    def drive(self, robot, command, remaining):
        self.pulses.clear()
        limit = GRIP_LIMIT if remaining is None else min(GRIP_LIMIT, remaining)
        if limit <= 0:
            return None, []
        self.samples = []
        try:
            result = robot.set_gripper(gripper=command, steps=limit)
            if not self.samples:
                raise RuntimeError("missing gripper feedback")
            return result, self.samples
        finally:
            self.samples = None


class ProgressMonitor:
    """One per single-episode H2 process. Never issue an action outside the native servo."""

    def __init__(self, primitives, *, adaptive=False, trajectory=False):
        if trajectory and not adaptive:
            raise ValueError("trajectory tracking requires adaptive motion")
        self.trajectory = trajectory
        self.via = ()
        self.hand_angles = None
        self.reference = None
        original = primitives.move_pose
        if getattr(original, "_progress_checked", False):
            raise ValueError("progress monitor already installed")
        self.samples = None
        self.adaptive = adaptive
        self.gaps = deque(maxlen=GAP_WINDOW)
        if adaptive:
            step = primitives._step_env

            @wraps(step)
            def observe_gap(driver, action):
                step(driver, action)
                self.gaps.append(float(driver._last_obs_gripper))

            primitives._step_env = observe_gap

        @wraps(original)
        def monitored(driver, xyz, *, max_steps=150, **kwargs):
            self.samples = None
            if not driver._recording:
                raise RuntimeError("M3 requires H2's per-step recording")
            if self.trajectory:
                from simpleharness.manipulation.trajectory import track, track_turn
                tracker = track
                if getattr(self.reference, "replan", None) is not None:
                    tracker = track_turn
                    kwargs["gaps"] = self.gaps
                result, self.samples = tracker(driver, xyz, via=self.via, hand_angles=self.hand_angles,
                                               reference=self.reference, max_steps=min(150, int(max_steps)), **kwargs)
                return result
            tolerances = (kwargs.get("tol", .012),) + (kwargs.get("ori_tol", .05),) * 2
            args = xyz, kwargs.get("target_pitch"), kwargs.get("target_yaw")
            detector = (WindowProgress(tolerances) if adaptive else
                        StallDetector(tolerances=tolerances, gain_caps=GAIN_CAPS,
                                      fraction=FRACTION, patience=PATIENCE))
            initial = _errors(driver.env.raw_obs(), *args)
            detector.sample(initial)
            samples = [(0, *initial)]
            used = 0
            limit = min(150, int(max_steps))
            if limit < 1:
                raise ValueError("max_steps must be positive")
            while used < limit:
                window = min(5 if adaptive else WINDOW, limit - used)
                before = driver.recorded_frame_count()
                result = original(driver, xyz, max_steps=window, **kwargs)
                # Native steps_used may count a final iteration without an action.
                steps = driver.recorded_frame_count() - before
                if not 0 <= steps <= window:
                    raise RuntimeError("invalid H2 control step count")
                used += steps
                if (result.get("terminated") or result.get("truncated") or result.get("error")
                        or result.get("interrupted") or result.get("status")):
                    break
                current = _errors(driver.env.raw_obs(), *args)
                samples.append((used, *current))
                decision = detector.sample(current)
                if decision == "reached":
                    break
                if steps < window:
                    # Never reissue a command after an unexplained early return.
                    break
                if decision == "stalled" and used < limit:
                    result = dict(result, status="stalled")
                    break
            self.samples = dict(status=result.get("status"), checks=samples)
            return dict(result, steps_used=used)

        monitored._progress_checked = True
        primitives.move_pose = monitored

    def consume(self):
        # The typed H2 MovePose result omits the primitive's additional fields.
        sample, self.samples = self.samples, None
        if sample is None:
            raise RuntimeError("H2 move did not reach the installed progress monitor")
        return sample
