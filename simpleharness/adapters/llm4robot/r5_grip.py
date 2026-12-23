"""Track measured jaw gaps during manipulation. Never infer object identity."""
from math import isfinite

import numpy as np
if __package__:
    from .r5_motion import _support
    from .r5_contact import matrix, ry
else:
    from r5_motion import _support
    from r5_contact import matrix, ry


class GripMonitor:
    """Track full closures across motions of either arm, including sync motions.

    Openings are normalized, not metric. The thresholds are R5 development
    heuristics. A residual gap can also come from contact with a fixture.
    """

    def __init__(self):
        self.reference = {}

    def update(self, op, args, status, opening):
        """Return a snapshot by arm. Preserve references on rejected commands."""
        closing = None
        if op == 'gripper' and status != 'rejected':
            arm, goal = args
            self.reference.pop(arm, None)
            if goal == 0:
                closing = arm
        feedback = {}
        for arm in ('left', 'right'):
            if arm != closing and arm not in self.reference:
                continue
            gap = opening.get(arm)
            if gap is None or not isfinite(gap):
                feedback[arm] = dict(signal='unknown')
                continue
            gap = float(gap)
            if arm == closing:
                if gap <= .025:
                    signal = 'near_closed'
                elif gap < .05 or status != 'completed':
                    signal = 'uncertain'
                else:
                    signal = 'residual_gap'
                    self.reference[arm] = gap
            else:
                initial = self.reference[arm]
                if gap <= .025 or gap < initial * .6:
                    signal = 'gap_shrank'
                elif gap > initial * 1.4:
                    signal = 'gap_grew'
                else:
                    signal = 'similar_gap'
            feedback[arm] = dict(signal=signal, opening=gap, reference=self.reference.get(arm))
        return feedback


def follow(points, before, after, frame, grip, arm='right', tolerance=.003):
    """Compare a stationary patch to the same patch moving rigidly with a TCP.

    Points must be selected from the object before motion, excluding fingers.
    A nearer obstacle hides the patch, so it cannot disprove either hypothesis.
    """
    p = np.asarray(points, dtype=float)
    if p.ndim != 2 or p.shape[1] != 3 or not 0 < tolerance < .02:
        raise ValueError('expected an Nx3 object surface and tolerance in metres')
    p = p[np.isfinite(p).all(axis=1)]
    if len(p) < 20:
        raise ValueError('need at least 20 visible points')
    if frame.step != after['step'] or before['step'] >= after['step']:
        raise ValueError('need a fresh RGB-D frame after motion')
    start, end = before['tcp'][arm], after['tcp'][arm]
    relative = (p - start['xyz']) @ matrix(start['quat_wxyz'])
    moved = relative @ matrix(end['quat_wxyz']).T + end['xyz']
    displacement = float(np.median(np.linalg.norm(moved - p, axis=1)))
    stayed = _support(p, frame, tolerance)
    carried = _support(moved, frame, tolerance)
    visual = 'unknown'
    pivot = None
    if displacement > 2 * tolerance:
        for label, a, b in [('followed', carried, stayed), ('stationary', stayed, carried)]:
            if (a['matched'] >= max(15, .45 * len(p)) and b['cleared'] >= .3 * len(p)
                    and b['matched'] < .2 * len(p)):
                visual = label
        # A rod can swing about the jaw axis while opening stays constant.
        # This coarse search is only a reason to re-localize, never evidence
        # of a stable grasp. Ignore patches with no departure evidence.
        if (visual == 'unknown' and stayed['cleared'] >= .4 * len(p)
                and stayed['matched'] < .2 * len(p)):
            best = carried['matched']
            for deg in (-20, -15, -10, -5, 5, 10, 15, 20):
                rot = matrix(end['quat_wxyz']) @ ry(np.deg2rad(deg))
                alt = relative @ rot.T + end['xyz']
                count = _support(alt, frame, tolerance)['matched']
                if count > best and count >= max(15, .5 * len(p), carried['matched'] + .2 * len(p)):
                    best = count
                    visual = 'possible_pivot'
                    pivot = deg
    signal = grip.get(arm, {}).get('signal', 'unknown')
    consistent = visual == 'followed' and signal == 'similar_gap'
    return dict(visual=visual, signal=signal, consistent=consistent, points=len(p),
                moved_m=displacement, stationary=stayed, following=carried, pivot_deg=pivot)
