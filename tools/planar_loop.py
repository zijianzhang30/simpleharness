"""One generated closed-loop Cell and at most one repair, on the simulator only."""

import json
import math
import signal
import subprocess
import time
from pathlib import Path

import numpy as np

from tools.planar import STEPS, planar_guide


SCHEMA = {"type": "object", "additionalProperties": False, "required": ["code"],
          "properties": {"code": {"type": "string"}}}

INSTRUCTION = """Return only one concise executable Python Cell in the code field. No outside tools or commentary.
Solve this in one call by writing your own bounded closed loop inside the Cell. Estimate the target from wrist RGB, move, measure the new image and correct as needed until aligned. Choose your own method. No supplied detector or motion mapping. No separate planning, look, or finish call. Use only np, math, Python and the documented robot and memory interfaces. No imports, files or private attributes.
robo.observe().rgb is a 256x256x3 uint8 RGB array. State and motion results use attributes. before and after are integer frame IDs. Count the actual control steps. Stop on lost target, stall, insufficient budget or unreliable motion. Set aligned = True only after checking the final image within 5 pixels. Otherwise set aligned = False. Print a brief final measurement. Prefer a short Cell."""


def request_text(remaining, seconds, retry=None):
    guide, separator, _ = planar_guide(2, seconds).partition("look(id)")
    if not separator or "memory.read(" not in guide:
        raise ValueError("unexpected planar prompt")
    text = guide + INSTRUCTION + f"\nRemaining budget: {remaining} control steps, {seconds} seconds."
    if retry is not None:
        text += ("\nLast chance. The attached image is current. Continue in the same persistent Cell namespace. "
                 "The previous Cell and feedback follow as JSON. Use the current state.\n" +
                 json.dumps(retry, ensure_ascii=False))
    return text


class CellDeadline(BaseException):
    pass


def execute_cell(toolkit, code, seconds):
    """Run through the regular audited H2 Cell tool on a dedicated Linux host process."""
    def expired(*_):
        raise CellDeadline()

    if seconds <= 0:
        raise CellDeadline()
    old = signal.signal(signal.SIGALRM, expired)
    try:
        signal.setitimer(signal.ITIMER_REAL, min(seconds, 30.))
        toolkit._globals["aligned"] = False
        result = toolkit.execute_tool("python", {"code": code}).result
        confirmed = toolkit._globals.get("aligned")
        ok = not any(result.get(k) for k in ("exception", "error", "episode_finished"))
        return ok and isinstance(confirmed, (bool, np.bool_)) and bool(confirmed), result
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


def generate(play, folder, text, image, *, model, codex_bin, codex_home, timeout, effort):
    """Use the configured H2 model transport with only one structured output and no tools."""
    folder.mkdir()
    workspace = folder / "workspace"
    workspace.mkdir()
    answer = folder / "answer.json"
    (folder / "prompt.txt").write_text(text)
    schema = folder / "schema.json"
    schema.write_text(json.dumps(SCHEMA))
    cmd = play._codex_argv(codex_bin=str(codex_bin), model=model, reasoning_effort=effort, mcp_url="",
                           workspace=workspace, last_message=answer, images=[str(image)],
                           base_url=None, api_key_env=None)
    i = next(i for i, arg in enumerate(cmd) if arg.startswith("mcp_servers.pyrualean.url="))
    cmd[i] = "mcp_servers={}"
    cmd[cmd.index("workspace-write")] = "read-only"
    cmd[-1:-1] = ["--output-schema", str(schema)]
    env = play._agent_environment(codex_home=codex_home, api_key_env=None)
    events = folder / "events.jsonl"
    with events.open("w") as out, (folder / "stderr.log").open("w") as err:
        subprocess.run(cmd, cwd=workspace, env=env, text=True, input=text, check=True,
                       timeout=timeout, stdout=out, stderr=err)
    audit = play._audit_events(events)
    if (audit["turns"] != 1 or audit["errors"] or audit["tool_calls"] or audit["shell_commands"]
            or audit["file_changes"] or not audit.get("total_tokens")):
        raise RuntimeError("invalid model generation receipt")
    obj = json.loads(answer.read_text())
    if set(obj) != {"code"} or not isinstance(obj["code"], str) or not obj["code"].strip():
        raise ValueError("empty Cell")
    return obj["code"], audit


def run_policy(play, toolkit, output, *, seconds, model, codex_bin, codex_home, effort="high"):
    start = time.perf_counter()
    deadline = start + seconds
    records = []
    retry = None
    for i in range(2):
        remaining = toolkit.remaining()
        if remaining <= 0 or time.perf_counter() >= deadline:
            break
        image = output / "initial.png"
        if i:
            state = toolkit._globals["robo"].state()
            if state.terminated or state.truncated:
                break
            image = output / "wrist.png" / f"{state.step:02}.png"
        text = request_text(remaining, seconds if not i else math.ceil(deadline-time.perf_counter()), retry)
        begin = time.perf_counter()
        code, audit = generate(play, output / f"gen{i+1}", text, image, model=model,
                               codex_bin=codex_bin, codex_home=codex_home, timeout=deadline-begin, effort=effort)
        ready = time.perf_counter()
        confirmed, res = execute_cell(toolkit, code, deadline-ready)
        done = time.perf_counter()
        records.append(dict(image=str(image.relative_to(output)), before=remaining, after=toolkit.remaining(),
                            generated_s=ready-begin, cell_s=done-ready, aligned=confirmed, audit=audit,
                            output=res.get("stdout", "")[:2000],
                            error=(res.get("exception") or res.get("error") or "")[-600:]))
        if confirmed or res.get("episode_finished"):
            break
        retry = dict(code=code, output=records[-1]["output"], error=records[-1]["error"])
    return dict(policy_wall_s=time.perf_counter()-start, attempts=records, steps=STEPS-toolkit.remaining())


def run_episode(play, host, cell, output, *, seconds, model, codex_bin, codex_home, rpent_root, effort="high"):
    from pyrualean.hosts.common import stop_all
    from pyrualean.libero import LiberoRobot

    output = Path(output).resolve()
    started = time.perf_counter()
    kit, daemons = host.boot(cell, output, env_only=True, rpent_root=rpent_root)
    ledger = play.Ledger()
    result = dict(model=model, reasoning_effort=effort, seed=cell.seed, status="incomplete")
    try:
        host.dump_card(kit, cell, output)
        robot = LiberoRobot(play._make_backend(host, kit), ledger=ledger, primitives="no-vla")
        toolkit = play.ArmToolkit(robot, arm="cells", workspace=output/"workspace", max_turns=2,
                                  images="none", feedback="pure")
        result.update(run_policy(play, toolkit, output, seconds=seconds, model=model,
                                 codex_bin=codex_bin, codex_home=codex_home, effort=effort))
        result.update(status="completed", sandbox_flags=toolkit.sandbox_flags)
        (output / "tool_turns.json").write_text(json.dumps(toolkit.turns, indent=2))
    except (CellDeadline, subprocess.TimeoutExpired):
        result["status"] = "timeout"
    finally:
        ledger.write_jsonl(output / "calls.jsonl")
        stop_all(kit, daemons)
        result["total_wall_s"] = time.perf_counter() - started
        (output / "result.json").write_text(json.dumps(result, indent=2))
    return result
