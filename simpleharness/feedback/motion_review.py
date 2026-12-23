"""Optional stall feedback. Reads only RGB observations and measured transitions."""

from math import dist, isfinite


class MotionReview:
    """One instance per episode. The controller and simulator own all actions."""

    def __init__(self):
        self.last_sent = None

    def packet(self, transition, fixed, wrist, read, displayed, automatic):
        """Call after assembling the normal endpoint views in fixed/wrist order."""
        t = transition
        previous = self.last_sent
        self.last_sent = (fixed.id, wrist.id) if automatic else None
        if (t.action != "move" or t.status != "stalled" or not t.steps or t.error
                or t.terminated or t.truncated or getattr(t, "control_steps_left", None) == 0
                or t.actual_delta is None or wrist.id != t.after):
            return None
        a = read(frame=t.before, camera="agentview")
        w = read(frame=t.before)
        if (w.id != t.before or a.state != w.state or fixed.state != wrist.state
                or a.camera != fixed.camera or w.camera != wrist.camera
                or (a.camera, w.camera) != ("agentview", "wrist")
                or a.state.step >= fixed.state.step):
            return None

        desired = tuple(x-y for x, y in zip(t.target[:3], a.state.eef_pos))
        actual = tuple(x-y for x, y in zip(fixed.state.eef_pos, a.state.eef_pos))
        if (len(actual) != 3 or len(desired) != 3 or len(t.actual_delta) != 3
                or not all(map(isfinite, (*actual, *desired, *t.actual_delta)))
                or dist(t.actual_delta, actual) > 1e-6):
            return None

        pre = (a.id, w.id)
        attach = automatic and previous != pre
        if attach:
            displayed.extend([a.rgb, w.rgb])
        layout = ("after then before, each fixed then wrist" if attach else
                  "after fixed and wrist, before pair previously returned" if automatic else
                  "custom views, use frame IDs for full views")
        return dict(
            transition=t.id,
            before_fixed_wrist=list(pre),
            after_fixed_wrist=[fixed.id, wrist.id],
            requested_xyz_mm=[round(x*1000, 1) for x in desired],
            actual_xyz_mm=[round(x*1000, 1) for x in actual],
            view_order=layout,
            added_frames=2 if attach else 0,
        )


REVIEW_HINT = (
    "Check what moved relative to the intended target in the fixed view. "
    "Use the wrist view to assess alignment and clearance, accounting for camera motion. "
    "Hand progress alone cannot identify contact. If the effect is unclear, "
    "reassess pose and clearance before retrying."
)


def recovery_hint(history, end_xyz):
    """Summarize the onset of a stall streak without inferring contact or object motion."""
    if len(history) < 2:
        return None
    first, last = history[-2:]
    if (len(history) >= 3 and history[-3].status == "stalled"
            or first.after != last.before or first.id + 1 != last.id):
        return None
    moves = []
    # Reconstruct the two starts from the observed endpoint and measured
    # displacements. This uses no additional frames or simulator queries.
    end = end_xyz
    for t in (last, first):
        if (t.action != "move" or t.status != "stalled" or not t.steps or t.error
                or t.terminated or t.truncated or t.actual_delta is None or t.after is None
                or getattr(t, "control_steps_left", None) == 0):
            return None
        start = tuple(x - dx for x, dx in zip(end, t.actual_delta))
        goal = t.target[:3]
        if len(start) != 3 or not all(map(isfinite, (*start, *goal))):
            return None
        gain = dist(start, goal) - dist(end, goal)
        item = dict(id=t.id, hand_xyz_gain_mm=round(gain*1000, 1), holding=getattr(t, "holding", None))
        diag = getattr(t, "diagnostic", None)
        if diag and diag.recent_ticks and diag.xyz_gain_m is not None:
            item.update(last_ticks=diag.recent_ticks, tail_gain_mm=round(diag.xyz_gain_m*1000, 1))
        moves.append(item)
        end = start
    return dict(moves=moves[::-1], check=(
        "Two stalled moves. Positive gain means the hand got closer to that move's XYZ goal. "
        "Compare views. What effect was last confirmed? Check grip, object motion and clearance. "
        "Treat occluded effects as unknown. Resume at the first unmet step. "
        "If blocked without progress, change approach before retrying."
    ))
