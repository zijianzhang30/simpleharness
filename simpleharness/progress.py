"""Progress checks for a fixed target and the H2 LIBERO integration."""

from collections import deque
from functools import wraps
from math import atan2, cos, dist, isfinite, sin, sqrt


WINDOW = 10
PATIENCE = 4
FRACTION = .05
GAIN_CAPS = (.002, .01, .01)  # metres, pitch radians, yaw radians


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


def estimate_holding(command, gaps):
    """Panda-only finger gap heuristic. A stable obstruction can also be a fixture."""
    if len(gaps) < 3 or not all(isfinite(g) and 0 <= g <= .085 for g in gaps):
        return None
    if max(gaps) - min(gaps) > .001:
        return None
    if command == -1:
        return False if min(gaps) >= .07 else None
    if max(gaps) <= .003:
        return False
    if min(gaps) >= .004 and max(gaps) <= .07:
        return True
    return None


class ProgressMonitor:
    """One per single-episode H2 process. Never issue an action outside the native servo."""

    def __init__(self, primitives, *, adaptive=False):
        original = primitives.move_pose
        if getattr(original, "_progress_checked", False):
            raise ValueError("progress monitor already installed")
        self.samples = None
        self.adaptive = adaptive
        self.gaps = deque(maxlen=3)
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
