"""A visual advisor for native Cells. Only the Cell executor can move the robot."""

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
import json
from threading import Event
from time import monotonic, time


ADVISOR_PROMPT = """Advise a Panda manipulation agent. You see the fixed camera then
the wrist camera, plus measured robot state. The executor can measure visible
surface points using calibrated depth, move in world coordinates, and open or
close the fingers. Provide one concise plain-text plan (up to 100 words).
Identify relevant objects, approach, order of operations and what to verify.
During recovery, diagnose the latest failed motions and suggest one concrete
change supported by current evidence. Avoid unmeasured coordinates, code and
tool calls. Treat earlier advice as provisional when the scene changes."""

EXECUTOR_HINT = """
You control the robot through Python Cells. A visual advisor suggests a plan
below and may provide an updated suggestion in observation.advisor after
repeated motion failures. Verify the advice against current measurements.
Use the normal action checks and stop conditions. The advisor cannot act.
"""

ASYNC_HINT = """
Start working independently. A visual advisor may send a suggestion in
observation.advisor based on an earlier view. Never wait or poll for it.
Check it against current measurements before using it. You alone control the
robot. Follow the normal action checks and stop conditions.
"""


def _failed_move(t):
    return (t["action"] == "move" and t["status"] in ("stalled", "not_reached", "blocked")
            and t["steps"] and not t["error"] and not t["terminated"]
            and not t["truncated"] and t.get("control_steps_left") != 0)


class CellAdvisor:
    """One initial plan and at most two consultations on distinct failure pairs."""

    def __init__(self, planner, output, encode):
        self.planner = planner
        self.output = output
        self.encode = encode
        self.task = None
        self.last_id = -1
        self.failures = 0
        self.recoveries = 0
        self.initial_s = 0.
        self.recovery_s = 0.

    def _snapshot(self, phase, packet, images):
        message = json.dumps(dict(task=self.task, phase=phase, state=packet["state"],
                                  transitions=packet["transitions"]), allow_nan=False)
        return message, tuple(bytes(image) for image in images)

    def _answer(self, snapshot, cancel, deadline):
        answer = "".join(self.planner(snapshot, cancel, deadline)).strip()
        if not answer:
            raise RuntimeError("empty advisor reply")
        return answer

    def _ask(self, phase, packet, images):
        start = monotonic()
        event = dict(phase=phase, frames=packet["frames"], transition=self.last_id)
        try:
            answer = self._answer(self._snapshot(phase, packet, images), Event(), start + 90)
            event["advice"] = answer
            return answer
        except (OSError, RuntimeError, ValueError) as exc:
            event["error"] = type(exc).__name__
            if phase == "initial":
                raise
            # A failed consultation must not hide the executor's motion feedback.
            return None
        finally:
            elapsed = monotonic() - start
            if phase == "initial":
                self.initial_s = elapsed
            else:
                self.recovery_s += elapsed
            event["seconds"] = elapsed
            with (self.output / "advisor.jsonl").open("a") as stream:
                stream.write(json.dumps(event, allow_nan=False) + "\n")

    def initial(self, task, packet, images):
        if self.task is not None:
            raise RuntimeError("use a fresh advisor for each episode")
        self.task = task
        return self._ask("initial", packet, images)

    def recovery(self, packet, views):
        state = packet["state"]
        if self.recoveries >= 2 or state["terminated"] or state["truncated"]:
            return None
        for t in packet["transitions"]:
            if t["id"] <= self.last_id:
                continue
            self.last_id = t["id"]
            if _failed_move(t):
                self.failures += 1
            else:
                self.failures = 0
        if self.failures < 2:
            return None
        self.failures = 0
        self.recoveries += 1
        return self._ask("recovery", packet, tuple(self.encode(im) for im in views[:2]))

    def timing(self, policy_wall_s):
        # PyRUA starts its policy clock after build_prompt. Follow-up advice is
        # already timed by the host inside the Python tool's feedback callback.
        return dict(advisor_model=self.planner.model, initial_s=self.initial_s,
                    recovery_attempts=self.recoveries, recovery_s=self.recovery_s,
                    combined_policy_s=None if policy_wall_s is None else policy_wall_s + self.initial_s)

    def close(self):
        self.planner.close()


@dataclass
class _Consultation:
    record: dict
    opening: float | None
    cancel: Event
    future: Future


class AsyncCellAdvisor(CellAdvisor):
    """Only the Cell thread reads the robot and decides whether to deliver advice."""

    def __init__(self, planner, output, encode):
        super().__init__(planner, output, encode)
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="advisor")
        self.pending = None
        self.calls = []
        self.cell = 0
        self.closed = False

    def _run(self, snapshot, cancel):
        start = monotonic()
        result = dict(started_at=time())
        try:
            if not cancel.is_set():
                result["advice"] = self._answer(snapshot, cancel, start + 90)
        except Exception as exc:
            # A transport failure must not suppress a Cell's ordinary feedback.
            if not cancel.is_set():
                result["error"] = type(exc).__name__
        result["seconds"] = monotonic() - start
        return result

    def _ask(self, phase, packet, images):
        state = packet["state"]
        record = dict(phase=phase, frames=list(packet["frames"]), transition=self.last_id,
                      step=state["step"], cell=self.cell)
        # Freeze all live data before handing it to the sole owner of the planner.
        snapshot = self._snapshot(phase, packet, images)
        cancel = Event()
        future = self.pool.submit(self._run, snapshot, cancel)
        self.pending = _Consultation(record, state.get("gripper_opening"), cancel, future)
        self.calls.append(self.pending)
        return ""

    def _resolve(self, status):
        job, self.pending = self.pending, None
        job.record.update(status=status, resolved_cell=self.cell, resolved_at=time())
        if status != "delivered":
            job.cancel.set()

    def _poll(self, state, fresh):
        job = self.pending
        if job is None:
            return None
        # An initial plan can survive an approach. A local diagnosis expires
        # when progress resumes. A gap in the five visible transitions could
        # hide a grasp or release, so never assume continuity across that gap.
        gap = fresh and fresh[0]["id"] != self.last_id + 1
        changed = (job.opening is not None and
                   abs(state["gripper_opening"] - job.opening) >= .004)
        local = job.record["phase"] == "recovery"
        if (gap or changed or any(t["action"] != "move" or t["error"] or
                                  (t.get("diagnostic") or {}).get("possible_slip") or
                                  (local and not _failed_move(t)) for t in fresh)):
            self._resolve("stale")
        elif job.future.done():
            answer = job.future.result().get("advice")
            self._resolve("delivered" if answer else "error")
            return answer
        elif not local and fresh and _failed_move(fresh[-1]):
            # Prefer a new diagnosis over an unfinished opening plan.
            self._resolve("stale")
        return None

    def recovery(self, packet, views):
        if self.closed:
            return None
        self.cell += 1
        state, history = packet["state"], packet["transitions"]
        if (state["terminated"] or state["truncated"] or
                (history and history[-1].get("control_steps_left") == 0)):
            if self.pending:
                self._resolve("ended")
            return None
        fresh = [t for t in history if t["id"] > self.last_id]
        answer = self._poll(state, fresh)
        if fresh:
            self.last_id = fresh[-1]["id"]
            if (_failed_move(fresh[-1]) and self.pending is None and self.recoveries < 2):
                self.recoveries += 1
                self._ask("recovery", packet, (self.encode(im) for im in views[:2]))
        return answer

    def close(self):
        if self.closed:
            return
        self.closed = True
        if self.pending:
            self._resolve("ended")
        self.pool.shutdown(wait=True)
        super().close()
        # Cancelled calls may still be unwinding while Terra works. Collect
        # their timing only after the episode, outside the feedback path.
        with (self.output / "advisor.jsonl").open("w") as stream:
            for job in self.calls:
                job.record.update(job.future.result())
                stream.write(json.dumps(job.record, allow_nan=False) + "\n")

    def timing(self, policy_wall_s):
        records = [job.record | (job.future.result() if job.future.done() else {}) for job in self.calls]
        return dict(advisor_model=self.planner.model, mode="async",
                    initial_s=records[0].get("seconds", 0.) if records else 0.,
                    recovery_attempts=self.recoveries,
                    recovery_s=sum(r.get("seconds", 0.) for r in records[1:]),
                    delivered=sum(r.get("status") == "delivered" for r in records),
                    combined_policy_s=policy_wall_s)


CRITIC_PROMPT = """Independently verify task progress in a robot episode. You have no control tools.
Each review contains the original fixed view, then the current fixed view and wrist view.
Use the task wording, compare objects and compartments, check for a wrong object, failed lift,
wrong destination, slip, or repeated obstruction. A closed jaw or reached pose is not proof.
If there is clear visual evidence of a problem, reply WARN followed by one short sentence
describing the evidence and what to recheck. Do not give code, coordinates, motion commands
or alternative plans. Otherwise reply only OK. Treat each review independently."""

CRITIC_HINT = """
An independent visual critic may flag a possible mistake in observation.advisor.
It describes earlier frames. Verify it against the current scene before relying on it.
Never wait for it. Silence is not evidence of success. You alone control motion.
"""


class AsyncCritic(AsyncCellAdvisor):
    """Review grasp, release and repeated stalls without blocking or commanding the arm."""

    def _log(self, event, job):
        with (self.output / "critic_events.jsonl").open("a") as stream:
            print(json.dumps(dict(event=event, **job.record)), file=stream)

    def _resolve(self, status):
        job = self.pending
        super()._resolve(status)
        self._log("resolved", job)

    def initial(self, task, packet, images):
        if self.task is not None:
            raise RuntimeError("use a fresh critic for each episode")
        self.task = task
        self.reference = bytes(images[0])
        self.deferred = None
        self.command = -1
        return ""

    def _snapshot(self, phase, packet, images):
        # Exclude policy text, success flags, diagnostics and the executor's rationale.
        state = packet["state"]
        motion = [{k: t.get(k) for k in ("action", "status", "gripper_command", "steps")}
                  for t in packet["transitions"]]
        msg = dict(task=self.task, checkpoint=phase, step=state["step"],
                   opening_m=state.get("gripper_opening"), recent_motion=motion)
        return json.dumps(msg, allow_nan=False), (self.reference, *images)

    def _poll(self, state, fresh):
        job = self.pending
        if job is None:
            return None
        gap = fresh and fresh[0]["id"] != self.last_id + 1
        changed = (job.opening is not None and
                   abs(state["gripper_opening"] - job.opening) >= .004)
        if (gap or changed or self.cell - job.record["cell"] > 2 or
                any(t["action"] == "gripper" or t["error"] or
                    t.get("gripper_command", self.command) != self.command or
                    (t.get("diagnostic") or {}).get("possible_slip") for t in fresh)):
            self._resolve("stale")
        elif job.future.done():
            answer = job.future.result().get("advice", "")
            if answer == "OK":
                self._resolve("clear")
            elif answer.startswith("WARN ") and 5 < len(answer) <= 500:
                self._resolve("delivered")
                return dict(source="visual_critic", frames=job.record["frames"],
                            observed_step=job.record["step"], warning=answer[5:])
            else:
                self._resolve("invalid" if answer else "error")
        return None

    def recovery(self, packet, views):
        if self.closed:
            return None
        self.cell += 1
        state, history = packet["state"], packet["transitions"]
        if (state["terminated"] or state["truncated"] or
                (history and (history[-1].get("control_steps_left") == 0 or history[-1]["error"]))):
            if self.pending:
                self._resolve("ended")
            return None
        fresh = [t for t in history if t["id"] > self.last_id]
        answer = self._poll(state, fresh)
        for t in fresh:
            self.last_id = t["id"]
            if not t["steps"]:
                continue
            cmd = t.get("gripper_command", self.command)
            if cmd != self.command:
                self.command = cmd
                self.deferred = "grasp" if cmd == 1 else "release"
            self.failures = self.failures + 1 if _failed_move(t) else 0
        if self.failures >= 2 and fresh:
            self.deferred = self.deferred or "repeated_stall"
            self.failures = 0
        if self.pending is None and self.deferred and len(self.calls) < 3:
            self._ask(self.deferred, packet, tuple(self.encode(im) for im in views[:2]))
            self._log("requested", self.pending)
            self.deferred = None
        return answer

    def timing(self, policy_wall_s):
        statuses = [job.record.get("status") for job in self.calls]
        return dict(mode="critic", advisor_model=self.planner.model, reviews=len(statuses),
                    delivered=statuses.count("delivered"), clear=statuses.count("clear"),
                    combined_policy_s=policy_wall_s)
