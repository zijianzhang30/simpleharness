"""Single simulation owner and one streaming planner. Only the owner can dispatch motion."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import json
from math import dist, remainder, tau
from queue import Empty, Queue
from threading import Event
from time import monotonic

from .phases import LIMIT, PhaseQueue, normalize
from simpleharness.manipulation import so3


def rows(chunks, speculative=False):
    """Decode [index, action] NDJSON. Executable Cells require a separate completed turn."""
    buf = ""
    count = cost = 0
    terminal = False
    for chunk in chunks:
        if not isinstance(chunk, str) or len(chunk) > 65536:
            raise ValueError("bad stream fragment")
        buf += chunk
        while "\n" in buf:
            line, buf = buf.split("\n", 1)
            if not line.strip():
                continue
            if len(line) > 8192 or terminal or count >= LIMIT:
                raise ValueError("unexpected or oversized phase")
            item = json.loads(line)
            if (not isinstance(item, list) or len(item) != 2 or type(item[0]) is not int
                    or item[0] != count or not isinstance(item[1], list) or not item[1]):
                raise ValueError("expected consecutive numbered actions")
            row = item[1]
            op = row[0]
            if speculative and op not in ("fly", "wait"):
                raise ValueError("drafts can only continue verified free flight or wait")
            if op in ("cell", "wait", "finish"):
                if count or (op == "cell" and (len(row) != 2 or not isinstance(row[1], str))) or (
                        op != "cell" and len(row) != 1):
                    raise ValueError("a control message must be the only row")
                terminal = True
                normalized = tuple(row)
            else:
                normalized = normalize(row)
                terminal = op == "fly"
            cost += len(normalized[1]) if op == "fly" else 1
            if cost > LIMIT:
                raise ValueError("waypoint limit exceeded")
            count += 1
            yield normalized
        if len(buf) > 8192:
            raise ValueError("oversized fragment")
    if buf.strip() or not count:
        raise ValueError("empty or unterminated plan")


class InvalidPlan(ValueError):
    """A rejected row must never be reinterpreted as an executable command."""


@dataclass
class _Request:
    number: int
    state: object
    draft: bool
    snapshot_step: int
    inbox: Queue = field(default_factory=Queue)
    cancel: Event = field(default_factory=Event)
    error: Exception | None = None
    start: float | None = None
    end: float | None = None

    def produce(self, planner, snapshot, deadline):
        self.start = monotonic()
        try:
            if self.cancel.is_set():
                return
            def fragments():
                for part in planner(snapshot, self.cancel, deadline):
                    if self.cancel.is_set():
                        return
                    yield part
                # Only a successful end-of-turn may seal a final line without LF.
                yield "\n"
            for row in rows(fragments(), self.draft):
                if self.cancel.is_set():
                    break
                self.inbox.put(row)
        except ValueError as exc:
            self.error = InvalidPlan(str(exc)[:120])
        except Exception as exc:
            self.error = exc
        finally:
            self.end = monotonic()
            self.inbox.put(None)

    def read(self, deadline):
        try:
            row = self.inbox.get(timeout=max(0., deadline - monotonic()))
        except Empty:
            raise TimeoutError("planner deadline") from None
        if self.error:
            raise self.error
        return row


def verified(before, target, t, state):
    """Draft premise: actual arrival, same grip, no missing ticks or stale pose."""
    return (t is not None and t.ok and t.status == "reached" and t.preflight == "verified"
            and t.steps > 0 and state.step > before.step
            and not state.terminated and not state.truncated
            and t.holding is not None and not getattr(getattr(t, "diagnostic", None), "possible_slip", False)
            and abs(state.gripper_opening - before.gripper_opening) < .004
            and dist(state.eef_pos, target[:3]) <= min(.008, t.tolerance_m)
            and (so3.distance(target, state) <= .05 if len(target) == 6 else
                 all(abs(remainder(a-b, tau)) <= .05 for a, b in zip(
                     target[3:] or (before.eef_pitch, before.eef_yaw), (state.eef_pitch, state.eef_yaw)))))


class Duplex:
    """Run once per episode. planner(snapshot, cancel, deadline) yields text deltas.

    The snapshot callback must copy any mutable data. The planner has no robot handle.
    A final fly row declares free space all the way to a known stopping pose. Only its
    successor can be prefetched, and only after fresh feedback can that draft be used.
    """

    def __init__(self, robot, planner, snapshot, *, cell=None, record=None, begin=None,
                 prefetch=True, stream=True, control_steps=None, recover_invalid=False):
        self.robot, self.planner, self.snapshot = robot, planner, snapshot
        self.cell, self.record, self.begin = cell, record or (lambda e: None), begin
        self.prefetch, self.stream = prefetch, stream
        self.control_steps = control_steps or (lambda: robot.state().step)
        self.queue = PhaseQueue(robot.state, robot.move, robot.gripper)
        self.recover_invalid = recover_invalid
        self.calls = 0
        self.last = None
        self.reason = None
        self.active = []

    def _issue(self, pool, deadline, target=None):
        state = self.robot.state()
        self.calls += 1
        req = _Request(self.calls, state, target is not None, state.step)
        snapshot = self.snapshot(state, target, self.reason)
        self.active.append(req)
        pool.submit(req.produce, self.planner, snapshot, deadline)
        return req

    def _close(self, req, status):
        req.cancel.set()
        self.active.remove(req)
        self.record(dict(event="planner", plan=req.number, draft=req.draft, step=req.snapshot_step, verified_step=req.state.step,
                         start=req.start, end=req.end, status=status))

    def _run_plan(self, req, pool, deadline, turns):
        state = req.state
        if self.begin:
            self.begin(req.number)
        q = self.queue
        version = q.start(carrying=bool(self.last and self.last.holding))
        draft = None
        self.reason = None
        try:
            # A draft never commits partial output. A normal stream may start on the first LF.
            iterator = iter(lambda: req.read(deadline), None)
            if req.draft or not self.stream:
                iterator = iter(list(iterator))
            for i, row in enumerate(iterator):
                if monotonic() >= deadline:
                    raise TimeoutError("episode deadline")
                if self.robot.state() != state:
                    self.reason = "state_changed"
                    break
                op = row[0]
                if op in ("wait", "finish", "cell"):
                    # Drain and validate the entire reply before delegating a single Python Cell.
                    if next(iterator, None) is not None:
                        raise ValueError("mixed control and motion")
                    if self.robot.state() != state:
                        self.reason = "state_changed"
                        break
                    if monotonic() >= deadline:
                        raise TimeoutError("episode deadline")
                    if op == "cell":
                        if not self.cell:
                            raise ValueError("Cells unavailable")
                        self.last = self.cell(row[1])
                        self.reason = "cell"
                    else:
                        self.reason = op
                    break
                if not q.offer(version, i, row):
                    raise RuntimeError("inactive plan")
                if op == "fly" and self.prefetch and self.calls < turns and not req.draft:
                    draft = self._issue(pool, deadline, row[1][-1])
                    if self.robot.state() != state:
                        self.reason = "state_changed"
                        break
                if req.error:
                    raise req.error
                ticks = self.control_steps()
                start = monotonic()
                if start >= deadline:
                    raise TimeoutError("episode deadline")
                t = q.step(version)
                end = monotonic()
                self.record(dict(event="dispatch", plan=req.number, index=i, action=op,
                                 start=start, end=end, transition=t.id if t else None,
                                 early=bool(req.start and (req.end is None or start < req.end))))
                if t is not None:
                    self.last = t
                before, state = state, self.robot.state()
                if q.reason:
                    self.reason = q.reason
                    break
                if draft and (not verified(before, row[1][-1], t, state)
                              or self.control_steps() - ticks != t.steps):
                    self.reason = "draft_invalidated"
                    break
            if draft:
                if self.reason or self.robot.state() != state:
                    self._close(draft, "discarded")
                    draft = None
                else:
                    draft.state = state
                    self.record(dict(event="handoff", plan=draft.number, step=state.step,
                                     overlap_s=max(0., min(end, draft.end or end) -
                                                   max(start, draft.start or end))))
            return draft
        finally:
            q.cancel(version, "finished")

    def run(self, *, turns, seconds):
        deadline = monotonic() + seconds
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="planner") as pool:
            try:
                req = None
                while req or self.calls < turns:
                    state = self.robot.state()
                    if state.terminated or state.truncated or (
                            self.last is not None and self.last.control_steps_left == 0):
                        return "environment_end"
                    if monotonic() >= deadline:
                        raise TimeoutError("episode deadline")
                    if req is None:
                        req = self._issue(pool, deadline)
                    if self.robot.state() != req.state:
                        self._close(req, "stale")
                        req = None
                        continue
                    try:
                        following = self._run_plan(req, pool, deadline, turns)
                    except InvalidPlan as exc:
                        if not self.recover_invalid:
                            raise
                        # Preserve any committed prefix. Never guess how to repair a command.
                        # Drop drafts tied to the malformed plan before requesting fresh RGB.
                        for pending in list(self.active):
                            self._close(pending, "invalid_plan" if pending is req else "discarded")
                        self.reason = ("Rejected invalid format (" + str(exc) + "). "
                                       "Inspect current state. Return valid numbered JSON lines only. "
                                       "For a Cell use exactly [0,[\"cell\",\"...\"]] with two closing brackets.")
                        req = None
                        continue
                    self._close(req, self.reason or "completed")
                    if self.reason == "finish":
                        return "finish"
                    req = following
                return "turn_limit"
            finally:
                for item in list(self.active):
                    self._close(item, "cancelled")
