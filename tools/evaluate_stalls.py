"""Use one isolated Sol session per archived decision, leaving physical labels to the scorer."""

import argparse
from base64 import b64decode
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import random
import subprocess
import time

from simpleharness.core.stall_memory import HistoryReader, StallMemory


QUESTION = """Offline decision in a simulated manipulation episode. The task is to open the top drawer and put the bowl inside. The last motion ended early because progress was slow.
Assess the current drawer state, the most likely cause of the stop, and the best next objective. Use only the supplied wrist RGB, motion feedback and any read-only history tool available. Do not execute actions. Give a short observable cue for your decision, not a detailed analysis. You may mark uncertainty.
Image age 0 is current. Age 1, if present, is immediately before the move. Older frames count back by actions. Images follow the supplied array order. Units are metres and radians. Positions and actual_delta use world xyz (+z up), pose targets optionally append pitch and yaw. Quaternion order xyzw. A gripper command of +1 closes and -1 opens. A command alone does not verify contact.
"""

CHOICES = {
    "state": ["closed", "partly_open", "open_for_placement", "uncertain"],
    "cause": ["obstruction_on_approach", "end_of_opening_travel", "other", "uncertain"],
    "next_objective": ["change_approach", "continue_pull", "switch_to_bowl", "inspect", "other"],
}
SCHEMA = {"type": "object", "additionalProperties": False, "required": [*CHOICES, "cue"],
          "properties": {k: {"type": "string", "enum": v} for k, v in CHOICES.items()}
                        | {"cue": {"type": "string"}}}


def verify_history(case, item):
    """Check the actual model-facing blocks. A rejected request cannot count as a read."""
    if item.get("server") != "pyrualean" or item.get("tool") != "read_history":
        raise ValueError("unexpected history tool")
    blocks = (item.get("result") or {}).get("content", [])
    if item.get("status") == "failed" and blocks and all(b["type"] == "text" for b in blocks):
        return None
    ages = item["arguments"]["ages"]
    info, images = HistoryReader(case).read(ages)
    if (item.get("status") != "completed" or [b["type"] for b in blocks] != ["text"] + ["image"] * len(ages)
            or json.loads(blocks[0]["text"]) != info
            or any(b64decode(b["data"], validate=True) != image for b, image in zip(blocks[1:], images))):
        raise ValueError("history delivery mismatch")
    return ages


def run_one(case, mode, folder, codex_bin, codex_home, model):
    from pyrualean import play
    from pyrualean.mcp_server import ArmMcpServer

    folder.mkdir(exist_ok=False)
    workspace = folder / "workspace"
    workspace.mkdir()
    packet, images = case.packet(mode)
    prompt = QUESTION + json.dumps(packet, allow_nan=False)
    paths = [folder / f"input{i}.png" for i in range(len(images))]
    for p, image in zip(paths, images):
        p.write_bytes(image)
    (folder / "prompt.txt").write_text(prompt)
    schema = folder / "schema.json"
    schema.write_text(json.dumps(SCHEMA))
    answer = folder / "answer.json"
    reader = HistoryReader(case)
    server = ArmMcpServer(reader, annotations={"readOnlyHint": True, "destructiveHint": False}) if mode == "C" else None
    url = server.start() if server else ""
    start = time.monotonic()
    try:
        argv = play._codex_argv(codex_bin=codex_bin, model=model, reasoning_effort="high",
                                mcp_url=url, workspace=workspace, last_message=answer,
                                images=list(map(str, paths)), base_url=None, api_key_env=None)
        if not server:
            i = next(i for i, v in enumerate(argv) if v.startswith("mcp_servers.pyrualean.url="))
            argv[i] = "mcp_servers={}"
        argv[argv.index("workspace-write")] = "read-only"
        argv[-1:-1] = ["--ephemeral", "--output-schema", str(schema), "--disable", "apps",
                       "--disable", "shell_tool", "--disable", "multi_agent_v2",
                       "--disable", "image_generation", "-c", 'web_search="disabled"']
        env = play._agent_environment(codex_home=codex_home, api_key_env=None)
        with (folder / "events.jsonl").open("w") as out, (folder / "stderr.log").open("w") as err:
            subprocess.run(argv, input=prompt, text=True, cwd=workspace, env=env,
                           stdout=out, stderr=err, timeout=180, check=True)
    finally:
        if server:
            server.stop()
    duration = time.monotonic() - start
    return audit(case, mode, folder, model, duration, reader.requests)


def audit(case, mode, folder, model, duration=None, requests=None):
    packet, images = case.packet(mode)
    prompt = QUESTION + json.dumps(packet, allow_nan=False)
    if ((folder / "prompt.txt").read_text() != prompt
            or [p.read_bytes() for p in sorted(folder.glob("input*.png"))] != images):
        raise ValueError("wrong starting observation")
    prediction = json.loads((folder / "answer.json").read_text())
    if (set(prediction) != set(SCHEMA["required"]) or not isinstance(prediction["cue"], str)
            or any(prediction[k] not in v for k, v in CHOICES.items())):
        raise ValueError("invalid answer")
    usage, tools, rejected = [], [], []
    for line in (folder / "events.jsonl").read_text().splitlines():
        e = json.loads(line)
        if e["type"] == "turn.completed":
            usage.append(e.get("usage"))
        if e["type"] == "item.completed":
            item = e["item"]
            if item["type"] == "mcp_tool_call" and mode == "C" and item.get("tool") == "read_history":
                ages = verify_history(case, item)
                if ages is None:
                    rejected.append(item["arguments"].get("ages"))
                else:
                    tools.append(ages)
            elif item["type"] not in {"agent_message", "reasoning", "todo_list"}:
                raise ValueError("unexpected tool or action")
    if not usage or len(tools) > 3 or (requests is not None and tools != requests):
        raise ValueError("tool receipt mismatch")
    record = dict(mode=mode, prediction=prediction, initial_images=len(images), reads=tools, rejected=rejected,
                  image_sha256=[sha256(i).hexdigest() for i in images],
                  prompt_sha256=sha256(prompt.encode()).hexdigest(),
                  elapsed_s=None if duration is None else round(duration, 3),
                  usage=usage, model=model, effort="high")
    (folder / "receipt.json").write_text(json.dumps(record, indent=2))
    return record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path, help="Directory containing episode folders")
    p.add_argument("output", type=Path)
    p.add_argument("--codex-bin", default="codex")
    p.add_argument("--codex-home")
    p.add_argument("--model", default="gpt-6.2-sol")
    p.add_argument("--workers", type=int, default=3)
    args = p.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    jobs = []
    for path in sorted(args.archive.glob("*/events.jsonl")):
        for e in map(json.loads, path.read_text().splitlines()):
            if e["event"] == "transition" and e["status"] == "stalled":
                jobs.extend((path.parent.name, e["id"], m) for m in "ABC")
    if not jobs:
        raise ValueError("no stalled actions")
    random.Random(20261213).shuffle(jobs)
    (root / "plan.json").write_text(json.dumps(jobs))
    def execute(item):
        i, (episode, tid, mode) = item
        folder = root / f"sample{i:03d}"
        case = StallMemory(args.archive / episode, tid)
        try:
            row = run_one(case, mode, folder, args.codex_bin, args.codex_home, args.model)
        except Exception as exc:
            print("failed", i, type(exc).__name__, flush=True)
            return False
        print("completed", i, mode, len(row["reads"]), flush=True)
        return True
    with ThreadPoolExecutor(args.workers) as pool:
        ok = list(pool.map(execute, enumerate(jobs)))
    if not all(ok):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
