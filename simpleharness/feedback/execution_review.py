"""Episode-local checks based on measured hand motion and public camera images."""
from collections import deque
from dataclasses import dataclass
from math import dist

import numpy as np


@dataclass(frozen=True)
class StalledApproach:
    """Remember a blocked direction for one hand until it moves or changes grip."""

    end: tuple
    target: tuple
    gain_m: float
    repeats: int
    tail_gain_m: float | None = None

    @classmethod
    def measure(cls, start, end, target, previous=None, *, tail_gain_m=None):
        remaining = dist(end, target)
        repeated = previous is not None and previous.continues(start, target)
        return cls(tuple(end), tuple(target), dist(start, target) - remaining,
                   previous.repeats + 1 if repeated else 1, tail_gain_m)

    def continues(self, start, target):
        if dist(start, self.end) > .005:
            return False
        blocked = np.subtract(self.target, self.end)
        requested = np.subtract(target, start)
        length = np.linalg.norm(blocked)
        if length < .005:
            return False
        along = float(requested @ blocked / length)
        # A short move back, a lateral offset or a new approach is allowed.
        return along > .005 and along >= .95 * np.linalg.norm(requested)

    def blocks(self, start, target):
        # A receding endpoint during sustained tracking lag is stronger
        # evidence than one incomplete but still advancing translation.
        receding = self.tail_gain_m is not None and self.tail_gain_m <= -.002
        repeated = self.repeats >= 2 and self.gain_m < .005
        return (receding or repeated) and self.continues(start, target)


class FinishReview:
    """Keep only fixed-camera references from this episode, with a bounded recheck."""

    def __init__(self):
        self.initial = self.before_open = None
        self.lifts = deque(maxlen=2)
        self.opening_seen = False
        self.measured_at = self.reviewed_at = None
        self.reminded = False
        self.first_point = None

    def sample(self, step, camera, pixel):
        """One point, even if repeatedly sampled, cannot check a spatial relation."""
        if step != self.reviewed_at:
            return
        point = (camera, tuple(pixel))
        if self.first_point is None:
            self.first_point = point
        elif point != self.first_point:
            self.measured_at = step

    def observe(self, step, fixed):
        if self.initial is None:
            self.initial = (step, fixed.copy())

    def closing(self):
        self.opening_seen = False

    def lifted(self, step, fixed):
        self.lifts.append((step, fixed.copy()))

    def opening(self, step, fixed):
        # A later full open after a partial release may show an empty hand.
        if not self.opening_seen:
            self.before_open = (step, fixed.copy())
            self.opening_seen = True

    def request(self, step, replies_left, steps_left):
        if replies_left <= 1 or steps_left <= 0:
            return None
        if self.reviewed_at != step:
            self.reviewed_at = step
            self.measured_at = self.first_point = None
            return 'compare'
        # Never spin on FINISH. Spend at most one additional reply per episode
        # and only if there is room to inspect and then act.
        if (not self.reminded and self.measured_at != step
                and replies_left >= 3 and steps_left >= 20):
            self.reminded = True
            return 'inspect'
        return None

    def references(self, step):
        refs = {}
        frames = [('initial_fixed', self.initial), ('before_open_fixed', self.before_open)]
        frames.extend((f'lift_fixed_{t}', (t, rgb)) for t, rgb in self.lifts)
        for label, frame in frames:
            if frame is not None and frame[0] < step and frame[0] not in refs:
                refs[frame[0]] = (label, frame[1])
        return {label: image for label, image in refs.values()}
