"""Optional ordered phase buffer. Only the simulation owner may step the robot."""
from collections import deque
from math import dist, isfinite
from numbers import Real
from threading import Lock

import numpy as np

LIMIT = 8


def _number(x):
    if isinstance(x, bool) or not isinstance(x, Real) or not isfinite(x):
        raise ValueError("expected a finite number")
    return float(x)


def normalize(row):
    """Copy each complete, independent command. Never interpret text as code."""
    if not isinstance(row, (tuple, list)) or not row or type(row[0]) is not str:
        raise ValueError("expected a phase list starting with an action name")
    kind = row[0]
    if kind in ('open', 'close') and len(row) == 1:
        return (kind,)
    if kind == "fly" and len(row) in (2, 3):
        if not isinstance(row[1], (list, tuple)) or not 1 <= len(row[1]) <= LIMIT:
            raise ValueError("fly requires 1..8 absolute free-space poses")
        legs = [normalize(("pose", point, *row[2:])) for point in row[1]]
        if len({len(leg[1]) for leg in legs}) != 1:
            raise ValueError("inconsistent flight dimensions")
        return kind, tuple(leg[1] for leg in legs), legs[0][2]
    if kind not in ('pose', 'delta') or len(row) not in (2, 3):
        raise ValueError("use ['pose' or 'delta', vector, optional_speed], ['open'] or ['close']")
    if not isinstance(row[1], (tuple, list, np.ndarray)):
        raise ValueError("expected a vector")
    v = tuple(_number(x) for x in row[1])
    speed = _number(row[2]) if len(row) == 3 else 1.
    if len(v) not in (3, 5, 6) or not .1 <= speed <= 1.:
        raise ValueError("expected 3, 5 or 6 coordinates and speed in [0.1, 1]")
    return kind, v, speed


class PhaseQueue:
    """One version per plan. A cancellation drops the tail, never interrupts a committed action."""

    def __init__(self, state, move, gripper):
        self.state, self.move, self.gripper = state, move, gripper
        self._lock = Lock()
        self._version = 0
        self._closed = True
        self._busy = False
        self._pending = deque()
        self.reason = None

    def start(self, *, carrying=False):
        with self._lock:
            if self._busy:
                raise RuntimeError("finish committed phase before starting a new plan")
            s = self.state()
            self._version += 1
            self._expected = s.step
            self._pending.clear()
            self._accepted = 0
            self._cost = 0
            self._carrying = carrying
            self._closed = False
            self.reason = None
            return self._version

    def _stop(self, reason):
        self._pending.clear()
        self._closed = True
        self.reason = reason

    def cancel(self, version, reason="cancelled"):
        with self._lock:
            if version == self._version and not self._closed:
                self._stop(reason)

    def offer(self, version, index, row):
        with self._lock:
            if self._closed or version != self._version:
                return False
            try:
                if type(index) is not int or index != self._accepted or index >= LIMIT:
                    raise ValueError("unexpected phase index")
                phase = normalize(row)
                self._cost += len(phase[1]) if phase[0] == "fly" else 1
                if self._cost > LIMIT:
                    raise ValueError("too many waypoints")
                self._pending.append(phase)
                self._accepted += 1
                return True
            except Exception:
                self._stop("invalid_phase")
                raise

    def step(self, version):
        """Consume one action. The producer may submit new rows during controller execution."""
        with self._lock:
            if version != self._version or self._closed or not self._pending:
                return None
            if self._busy:
                raise RuntimeError("one execution owner required")
            self._busy = True
            row = self._pending.popleft()
        try:
            s = self.state()
            if s.step != self._expected or s.terminated or s.truncated:
                self.cancel(version, "stale_or_done")
                return None
            op = row[0]
            if op == "fly":
                previous = s.eef_pos
                for point in row[1]:
                    if dist(previous[:2], point[:2]) > .30:
                        self.cancel(version, "planar_limit")
                        return None
                    previous = point
            if op in ("pose", "delta"):
                origin = s.eef_pos[:2] if op == "pose" else (0., 0.)
                if dist(origin, row[1][:2]) > .30:
                    self.cancel(version, "planar_limit")
                    return None
            with self._lock:
                if self._closed:
                    return None
                # Commit one action. Further cancellations only affect its successors.
            if op in ("open", "close"):
                t = self.gripper(1 if op == "close" else -1)
            elif op == "fly":
                t = self.move(pose=row[1][-1], via=row[1][:-1], speed=row[2])
            else:
                t = self.move(**{op: row[1]}, speed=row[2])
            if getattr(getattr(t, "diagnostic", None), "possible_slip", False):
                self.cancel(version, "possible_slip")
            elif not t.ok or t.terminated or t.truncated or t.control_steps_left == 0:
                self.cancel(version, t.status if op != 'close' else 'close_unconfirmed')
            elif op == "open":
                self._carrying = False
            elif (op == "close" or self._carrying) and t.holding is not True:
                self.cancel(version, "holding_unconfirmed")
            elif t.holding is True:
                self._carrying = True
            self._expected = self.state().step
            return t
        except BaseException:
            self.cancel(version, "interrupted")
            raise
        finally:
            with self._lock:
                self._busy = False
