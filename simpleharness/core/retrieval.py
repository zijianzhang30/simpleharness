"""Feedback-triggered RGB retrieval. All decisions use measured episode data."""

from math import dist

import numpy as np

_INTERRUPTED = {"stalled", "not_reached", "blocked", "step_limit"}


def _recent(history):
    """At most three contiguous unsuccessful moves under the same grip command."""
    selected = [history[-1]]
    for prior in reversed(history[-3:-1]):
        if (prior.action != "move" or prior.status not in _INTERRUPTED
                or prior.after != selected[-1].before or prior.error or not prior.steps
                or prior.gripper_command != selected[-1].gripper_command):
            break
        selected.append(prior)
    return tuple(reversed(selected))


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
        elif len(t.target) == 6:
            row["target_pitch_yaw_roll_rad"] = t.target[3:]
            row["orientation_error_rad"] = t.orientation_error_rad
            row["orientation_tolerance_rad"] = t.orientation_tolerance_rad
    else:
        row.update(command=t.gripper_command, opening_before_m=state.gripper_opening,
                   opening_delta_m=t.opening_delta)
        if getattr(t, "settled", None) is not None:
            row.update(settled=t.settled, opening_m=t.opening_m, holding=t.holding)
    return row


class Retrieval:
    """Hold at most one event until H2 assembles the Cell's final feedback."""

    def __init__(self, mode, *, adaptive=False, birdview=None):
        if mode not in ("M1", "M2", "M3"):
            raise ValueError("memory_mode must be M1, M2 or M3")
        self.mode = mode
        self.adaptive = adaptive
        self.birdview = birdview
        if adaptive and mode == "M1":
            raise ValueError("adaptive memory requires active retrieval")
        if birdview is not None and not adaptive:
            raise ValueError("recovery view requires adaptive memory")
        self.pending = None

    def observe(self, history, frames):
        t = history[-1]
        if t.terminated or t.truncated or t.after is None:
            self.pending = None
            return
        match = _select(history, frames)
        if self.adaptive:
            self.pending = None
            if t.action == "move" and t.status in _INTERRUPTED and t.steps and not t.error:
                match = (t.status, _recent(history))
            elif getattr(getattr(t, "diagnostic", None), "possible_slip", False):
                match = ("possible_slip", (t,))
            elif (t.action == "gripper" and t.gripper_command == 1
                  and getattr(t, "settled", False) and t.holding is False):
                match = ("empty_close", (t,))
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
        views = {}
        last = selected[-1]
        step = frames[last.after].state.step
        if self.adaptive:
            # Summarize intermediate attempts numerically. Show only the endpoints.
            ids = list(dict.fromkeys([selected[0].before, last.after]))
            paired = next((i for i, f in frames.items()
                           if f.camera == "agentview" and f.state.step == step), None)
            if paired is not None:
                ids.append(paired)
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
                if self.adaptive:
                    f = frames[i]
                    views[str(position)] = dict(camera=f.camera, step=f.state.step, frame=i)
            if self.birdview is not None:
                try:
                    top = np.asarray(self.birdview(step))
                    if top.dtype != np.uint8 or top.shape != frames[last.after].rgb.shape:
                        raise ValueError("invalid birdview")
                except (RuntimeError, ValueError, KeyError, OSError) as exc:
                    record(dict(event="birdview_unavailable", error=type(exc).__name__))
                else:
                    views[str(len(displayed))] = dict(camera="birdview", step=step)
                    displayed.append(top)
        event = dict(event="retrieval", mode=self.mode, reason=reason, latest_transition=self.latest,
                     transitions=[t.id for t in selected], frames=ids, added=added,
                     image_indices=positions, provided=self.mode != "M1")
        context = {}
        if self.adaptive:
            context = dict(views_by_image_index=views, attempt_steps=sum(t.steps or 0 for t in selected))
            event.update(context)
        record(event)
        if self.mode != "M1":
            return dict(reason=reason, latest_transition=self.latest, frame_to_image_index_zero_based=positions,
                        history=[_summary(t, frames) for t in selected], **context)
        return None
