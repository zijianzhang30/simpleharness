"""Feedback-triggered RGB retrieval. All decisions use measured episode data."""

from math import dist

import numpy as np


def _planned(t, frames):
    p = frames[t.before].state.eef_pos
    return tuple(x - y for x, y in zip(t.target, p))


def _low_progress(t, frames):
    if t.action != "move" or t.error or t.after is None or t.error_m is None:
        return False
    requested = dist(t.target[:3], frames[t.before].state.eef_pos)
    return requested >= .003 and t.error_m >= .8 * requested


def _select(history, frames):
    t = history[-1]
    previous = history[-2] if len(history) > 1 else None
    if t.action == "move":
        if t.status == "stalled":
            return "stalled", (t,)
        if (previous and previous.after == t.before and _low_progress(previous, frames)
                and _low_progress(t, frames)):
            return "two_low_progress_moves", (previous, t)
        if t.status in {"not_reached", "step_limit", "blocked", "timeout"}:
            return t.status, (t,)
    elif t.action == "gripper":
        if t.status in {"blocked", "timeout", "settle_timeout", "no_steps", "error"}:
            return "gripper_" + t.status, (t,)
        if t.opening_delta is not None:
            # A gap change contrary to the command. Contact alone is ambiguous.
            if t.opening_delta * t.gripper_command > .002:
                return "opposite_gap_change", (t,)
    return None


def _summary(t, frames):
    state = frames[t.before].state
    row = dict(id=t.id, action=t.action, status=t.status, frames=[t.before, t.after], steps=t.steps)
    if t.action == "move":
        row.update(requested_delta_m=_planned(t, frames), actual_delta_m=t.actual_delta,
                   error_m=t.error_m, actual_rotation_xyzw=t.actual_rotation)
        if len(t.target) == 5:
            row["target_pitch_yaw_rad"] = t.target[3:]
    else:
        row.update(command=t.gripper_command, opening_before_m=state.gripper_opening,
                   opening_delta_m=t.opening_delta)
        if getattr(t, "settled", None) is not None:
            row.update(settled=t.settled, opening_m=t.opening_m, holding=t.holding)
    return row


class Retrieval:
    """Hold at most one event until H2 assembles the Cell's final feedback."""

    def __init__(self, mode):
        if mode not in ("M1", "M2", "M3"):
            raise ValueError("memory_mode must be M1, M2 or M3")
        self.mode = mode
        self.pending = None

    def observe(self, history, frames):
        t = history[-1]
        if t.terminated or t.truncated or t.after is None:
            self.pending = None
            return
        match = _select(history, frames)
        if match:
            reason, selected = match
            self.pending = (reason, selected, frames)
        self.latest = t.id

    def flush(self, displayed, record):
        if self.pending is None:
            return None
        reason, selected, frames = self.pending
        self.pending = None
        ids = list(dict.fromkeys(i for t in selected for i in (t.before, t.after)))
        positions, added = {}, []
        if self.mode != "M1":
            for i in ids:
                rgb = frames[i].rgb
                position = next((j for j, image in enumerate(displayed)
                                 if isinstance(image, np.ndarray) and np.array_equal(image, rgb)), None)
                if position is None:
                    position = len(displayed)
                    displayed.append(rgb)
                    added.append(i)
                positions[str(i)] = position
        event = dict(event="retrieval", mode=self.mode, reason=reason, latest_transition=self.latest,
                     transitions=[t.id for t in selected], frames=ids, added=added,
                     image_indices=positions, provided=self.mode != "M1")
        record(event)
        if self.mode != "M1":
            return dict(reason=reason, latest_transition=self.latest, frame_to_image_index_zero_based=positions,
                        history=[_summary(t, frames) for t in selected])
        return None
