"""Opt-in streaming policy for a fresh H2 simulation, with the standard Python Cell fallback."""
from dataclasses import asdict
import json
import signal
from pathlib import Path
from time import monotonic

from simpleharness.core.duplex import Duplex
from simpleharness.feedback.motion_review import MotionReview


FORMAT = """
Each response is one short plan. Output ONLY numbered JSON lines, no fences or commentary.
Number from zero, up to 8 actions including all fly waypoints. One complete line can start
motion immediately. A reply cannot retract an earlier line. The two current images are
agentview then wrist at the indicated step. For a fresh snapshot choose ONE of:
- Motion lines [0,["pose",[x,y,z],speed]] then [1,["delta",[dx,dy,dz]]] etc. As in move,
  speed is optional. Use 3, 5 or 6 values with the documented pose/delta conventions.
  Open/close use [i,["open"]] or
  [i,["close"]]. Each is checked before the next one. Stop before needing visual evidence.
- A final motion line [i,["fly",[[x1,y1,z1],[x2,y2,z2]],speed]] explicitly authorizes
  uninterrupted travel through 1-8 absolute poses in known clear free space. Use the same
  pose dimension throughout, shallow turns only (<=60 degrees), ample clearance and no
  contact, grip changes or uncertain alignment. End with a full stop before contact.
- One line [0,["cell","..."]] for a complete persistent Python Cell using the documented
  robot, memory, geometry and look tools. Only a completed reply can run a Cell.
  In a Cell robo.move(pose=end, via=[p1,p2]) enables the same free-flight blending.
  robo.move(phases=[["pose",p],["close"]]) executes a checked, ordered segment.
- One line [0,["finish"]] to stop. The environment determines success.
For an IN_FLIGHT snapshot the images and state PRECEDE a flight ending at planned_end.
Return ONLY [0,["fly",...]] for a clear absolute continuation conditional on successful
arrival, or [0,["wait"]] for real feedback. No contact, grasp or other actions in a draft.
"""


class CellLimit(BaseException):
    """Interrupt Cell code even if it catches Exception."""


def run_policy(toolkit, planner, *, seconds, turns, stream=True, prefetch=True):
    """All calls into the host, including image acquisition, happen on this thread."""
    from pyrualean.arms import _to_png

    deadline = monotonic() + seconds
    robot = toolkit._globals["robo"]
    memory = toolkit._globals["memory"]
    review = MotionReview()
    cell_output = {}
    extra_images = []

    def capture(state, target, reason):
        fixed, wrist = robot.observe("agentview"), robot.observe("wrist")
        if fixed.state != state or wrist.state != state:
            raise RuntimeError("observations changed while snapshotting")
        views = [fixed.rgb, wrist.rgb]
        history = memory.search()[-5:]
        packet = dict(mode="IN_FLIGHT" if target else "FRESH", planned_end=target,
                      state=dict(asdict(state), pose6=state.pose6), frames=[fixed.id, wrist.id], last_status=reason,
                      transitions=[asdict(t) for t in history], cell=dict(cell_output))
        if history and not target:
            info = review.packet(history[-1], fixed, wrist, memory.read, views, True)
            if info:
                packet["review"] = info
                toolkit._record_rgb(dict(event="motion_review", **info))
        images = tuple(_to_png(image) for image in views) + tuple(extra_images)
        cell_output.clear()
        extra_images.clear()
        return json.dumps(packet, allow_nan=False), images

    def begin(number):
        toolkit._cell_index = number
        toolkit._segment.clear()
        toolkit._diagnostics.clear()

    def run_cell(code):
        # ArmToolkit increments the counter on entry. Keep a single turn numbering scheme.
        toolkit._cell_index -= 1
        def expire(*_):
            raise CellLimit()

        remaining = min(30., deadline-monotonic())
        if remaining <= 0:
            raise TimeoutError("Cell deadline")
        previous = signal.signal(signal.SIGALRM, expire)
        try:
            signal.setitimer(signal.ITIMER_REAL, remaining)
            response = toolkit.execute_tool("python", {"code": code})
        except CellLimit:
            raise TimeoutError("Cell deadline") from None
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, previous)
        cell_output["result"] = json.dumps(response.result, default=str)[:4096]
        extra_images.extend(response.images)
        history = memory.search()
        return history[-1] if history else None

    loop = Duplex(robot, planner, capture, cell=run_cell, begin=begin, record=toolkit._record_rgb,
                  stream=stream, prefetch=prefetch, control_steps=toolkit.robo._backend.env_steps,
                  recover_invalid=True)
    outcome = loop.run(seconds=seconds, turns=turns)
    state = robot.state()
    return dict(outcome=outcome, requests=loop.calls, steps=toolkit.robo._backend.env_steps(), state_step=state.step,
                terminated=state.terminated, truncated=state.truncated)


def run_episode(play, host, cell, args, build_prompt):
    from pyrualean.hosts.common import stop_all
    from pyrualean.libero import LiberoRobot
    from simpleharness.core.codex_stream import CodexPlanner
    from simpleharness.core.retrieval import Retrieval

    started = monotonic()
    output = Path(args.output)
    kit, daemons = host.boot(cell, output, env_only=True, rpent_root=args.rpent_root)
    ledger = play.Ledger()
    result = dict(model=args.model, status="incomplete", seed=cell.seed)
    try:
        card = host.dump_card(kit, cell, output)
        prompt = build_prompt("cells", card).replace("Python calls,", "planning turns,") + FORMAT
        (output / "prompt.txt").write_text(prompt)
        robot = LiberoRobot(play._make_backend(host, kit), ledger=ledger, primitives="no-vla")
        workspace = output / "workspace"
        toolkit = play.ArmToolkit(robot, arm="cells", workspace=workspace, max_turns=args.turns,
                                  images="none", feedback="pure")
        # Match the 40-episode host: M3 control with passive history and stall evidence.
        toolkit._retrieval = Retrieval("M1", adaptive=False)
        planner = CodexPlanner(prompt, workspace, args.model,
                               play._agent_environment(codex_home=None, api_key_env=None))
        try:
            result.update(run_policy(toolkit, planner, seconds=args.seconds, turns=args.turns,
                                     stream=not args.no_stream, prefetch=not args.no_prefetch))
        finally:
            planner.close()
        result.update(status="completed", environment_success=bool(robot._backend.solved()),
                      env_steps_total=robot._backend.env_steps())
    except TimeoutError:
        result["status"] = "timeout"
    finally:
        try:
            ledger.write_jsonl(output / "calls.jsonl")
            result["total_wall_s"] = monotonic() - started
            (output / "result.json").write_text(json.dumps(result, indent=2))
        finally:
            stop_all(kit, daemons)
    return result
