"""Continue one archived LIBERO prefix under M3 with a controlled memory handoff."""

import json
from pathlib import Path

from simpleharness.adapters.libero.libero_rgb import prompt, toolkit_for
from simpleharness.core.stall_memory import HistoryReader, StallMemory


def restore(host, source, stop_id):
    """Replay numeric commands only. Abort before policy startup on a mismatched state."""
    states = {}
    control_steps = 0
    api = host._globals["robo"]
    with (Path(source) / "events.jsonl").open() as stream:
        for line in stream:
            entry = json.loads(line)
            if entry["event"] == "frame":
                states[entry["id"]] = entry["state"]
            if entry["event"] != "transition":
                continue
            host._cell_index = entry["cell"]
            values = entry["request"]
            if entry["action"] == "move":
                t = api.move(delta=values) if entry["relative"] else api.move(pose=values)
            elif entry["action"] == "gripper" and len(values) == 1:
                t = api.gripper(values[0])
            else:
                raise ValueError("unsupported action")
            control_steps += t.steps
            if (t.id != entry["id"] or t.status != entry["status"] or t.steps != entry["steps"]
                    or list(t.target) != entry["target"] or t.gripper_command != entry["gripper_command"]):
                raise RuntimeError("replay action mismatch")
            for fid in (t.before, t.after):
                state = host._globals["memory"].read(frame=fid).state
                if any(list(getattr(state, k)) != states[fid][k]
                       for k in ("eef_pos", "eef_quat", "joint_pos", "gripper_qpos")):
                    raise RuntimeError("replay state mismatch")
            if t.id == stop_id:
                if t.status != "stalled" or host.robo._backend.env_steps() != control_steps:
                    raise RuntimeError("invalid handoff")
                return control_steps, t.gripper_command, entry["cell"]
    raise ValueError("missing transition")


def install_handoff(play, tools, joints, source, out, transition, mode, budget, turns, seconds):
    """Install before boot in a fresh simulator process, keeping new interactions identical."""
    case = StallMemory(source, transition)
    packet, images = case.packet(mode)
    reader = HistoryReader(case) if mode == "C" else None
    trace = out / "events.jsonl"
    base = toolkit_for(play.ArmToolkit, trace, joint_positions=joints, memory_mode="M3",
                       control_budget=budget, libero_tools=tools, settle_gripper=case.settle_gripper)
    saved = {}

    class Branch(base):
        def __init__(self, *args, **kwargs):
            warm = base(*args, **kwargs)
            used, command, cell = restore(warm, source, transition)
            if used >= budget or cell >= turns:
                raise RuntimeError("no remaining budget")
            trace.rename(out / "prefix.jsonl")
            super().__init__(*args, initial_gripper=command, **kwargs)
            self.max_turns = turns - cell
            saved.update(prefix_steps=used, remaining_steps=budget-used, last_command=command,
                         remaining_calls=self.max_turns, same_robot_endpoints=True)
            (out / "handoff.json").write_text(json.dumps(saved))

        def get_tools_spec(self):
            return super().get_tools_spec() + (reader.get_tools_spec() if reader else [])

        def execute_tool(self, name, input_dict):
            if reader and name == "read_history":
                return reader.execute_tool(name, input_dict)
            return super().execute_tool(name, input_dict)

    def build_prompt(arm, card, **kwargs):
        reset, archived = out / "settled-state.json", source / "settled-state.json"
        if reset.exists() != archived.exists() or (reset.exists() and reset.read_bytes() != archived.read_bytes()):
            raise RuntimeError("reset mismatch")
        meta = json.loads((source / "result.json").read_text())
        if card.task_language != meta["task_language"]:
            raise RuntimeError("task language mismatch")
        saved["reset_receipt_verified"] = reset.exists()
        (out / "handoff.json").write_text(json.dumps(saved))
        card.images.clear()
        for i, rgb in enumerate(images):
            target = out / f"input{i}.png"
            target.write_bytes(rgb)
            card.images[f"input{i}"] = str(target)
        task = prompt(card.task_language, steps=saved["remaining_steps"], turns=saved["remaining_calls"],
                      seconds=seconds, settle_gripper=case.settle_gripper)
        task = task.replace("The initial image is high resolution. Subsequent frames use a 256x256 raster.",
                            "All wrist images use a 256x256 raster.")
        return (task + "\nContinue the episode from the supplied wrist observation after a slow move "
                "stopped early. The budget above is what remains. The Cell namespace and memory start "
                "fresh here. The gripper retains its last command. Input images follow the array order. "
                "Age 0 is this handoff, age 1 is immediately before its last motion. If a separate "
                "read_history tool is available it refers only to actions before this handoff, with "
                "fixed ages throughout the run.\n" + json.dumps(packet, allow_nan=False))

    play.ArmToolkit = Branch
    play.build_prompt = build_prompt
