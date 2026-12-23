"""Robot-independent planning and feedback. No motion commands or task labels.

Coordinates are in one right-handed metric frame. The caller supplies kinematic
previews, hand dimensions and synchronized measurements for its own platform.
"""
from dataclasses import dataclass
from itertools import product
import math

import numpy as np


def xyz(point):
    p = np.asarray(point, float)
    if p.shape != (3,) or not np.isfinite(p).all():
        raise ValueError("expected finite XYZ in metres")
    return p


@dataclass(frozen=True)
class Hand:
    position: tuple
    gap_m: float | None
    squeezing: bool | None
    measured: bool = True

    def __post_init__(self):
        object.__setattr__(self, 'position', tuple(xyz(self.position)))
        if self.gap_m is not None and (not math.isfinite(self.gap_m) or self.gap_m < 0):
            raise ValueError("invalid measured finger gap")


def grip_status(hand, empty_m, previous=None, drop_m=None):
    """An obstruction is evidence only. Never infer an object identity from aperture."""
    if not math.isfinite(empty_m) or empty_m < 0:
        raise ValueError("invalid empty closure tolerance")
    if hand.squeezing is None or hand.gap_m is None:
        return 'unknown'
    if not hand.squeezing:
        return 'not_squeezing'
    if not hand.measured:
        return 'estimated_contact' if hand.gap_m > empty_m else 'unknown'
    if hand.gap_m <= empty_m:
        return 'empty_or_lost'
    if previous and previous.measured and previous.squeezing and previous.gap_m is not None:
        if drop_m is not None and previous.gap_m - hand.gap_m > drop_m:
            return 'gap_decreased'
    return 'possible_contact'


def translate(hands, center, separation=None):
    """Preserve all offsets by default. An explicit B-A vector is for independent loads."""
    if not hands:
        raise ValueError('no hands')
    offsets = np.array([h.position for h in hands.values()])
    offsets -= offsets.mean(axis=0)
    if separation is not None:
        if len(hands) != 2:
            raise ValueError('a separation needs two hands')
        delta = xyz(separation) * .5
        offsets = np.stack([-delta, delta])
    return {a: (xyz(center) + offset).tolist() for a, offset in zip(hands, offsets)}


@dataclass
class Path:
    """One candidate from the platform planner. sample(fractions) returns N x K x 3 tool points."""
    payload: object
    steps: int
    cost: float
    sample: object


@dataclass
class Route:
    paths: dict
    assignment: dict
    steps: int
    clearance_m: float | None
    cost: float


class RouteError(ValueError):
    """A valid request with no acceptable path. Distinguish it from malformed input."""
    def __init__(self, reason, detail='', failures=None):
        self.reason = reason
        self.failures = failures or {}
        super().__init__(f'no feasible route ({reason}) {detail}'.rstrip())


def choose_route(arms, targets, preview, *, clearance_m, exchange=False, budget=None):
    """Rank time-aligned candidate paths. Keep source identities unless explicitly interchangeable.

    preview(arm, target) yields feasible Path options without actuation. Its samples
    must describe the same interpolation the platform will actually execute.
    """
    arms = tuple(arms)
    if len(arms) not in (1, 2) or len(set(arms)) != len(arms) or len(targets) != len(arms):
        raise ValueError('supply one target per distinct active arm')
    if not math.isfinite(clearance_m) or clearance_m < 0:
        raise ValueError('invalid clearance')
    variants = [tuple(targets)]
    if exchange and len(arms) == 2:
        variants.append(tuple(reversed(targets)))
    best = None
    shortest = None
    widest = None
    for variant in variants:
        options = [list(preview(a, targets[t])) for a, t in zip(arms, variant)]
        for paths in product(*options):
            if any(p.steps < 1 or not math.isfinite(p.cost) or p.cost < 0 for p in paths):
                raise ValueError('invalid trajectory cost or length')
            steps = max(p.steps for p in paths)
            shortest = steps if shortest is None else min(shortest, steps)
            if budget is not None and steps > budget:
                continue
            cost = steps + sum(p.cost for p in paths)
            if best and cost >= best.cost:
                continue
            distance = None
            if len(paths) == 2:
                times = np.linspace(0., 1., steps+1)
                samples = [np.asarray(p.sample(times), float) for p in paths]
                if any(s.ndim != 3 or s.shape[0] != len(times) or not s.shape[1]
                       or s.shape[-1] != 3 or not np.isfinite(s).all() for s in samples):
                    raise ValueError('invalid sampled trajectory')
                distance = float(np.linalg.norm(samples[0][:, :, None, :] -
                                                samples[1][:, None, :, :], axis=-1).min())
                if distance < clearance_m:
                    widest = distance if widest is None else max(widest, distance)
                    continue
            best = Route(dict(zip(arms, paths)), dict(zip(arms, variant)), steps, distance, cost)
    if best is None:
        if widest is not None:
            raise RouteError('clearance', f'Best sampled gap {widest:.4f} m < {clearance_m:.4f} m. Separate the arms')
        if shortest is not None:
            raise RouteError('budget', f'Need at least {shortest} steps, have {budget}')
        raise RouteError('no_path')
    return best
