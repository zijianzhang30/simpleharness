"""Read-only views of an interrupted movement for paired memory experiments."""

import json
from pathlib import Path


_STATE = ("eef_pos", "eef_quat", "eef_pitch", "eef_yaw", "joint_pos", "gripper_qpos", "gripper_opening")
_ACTION = ("action", "target", "gripper_command", "actual_delta", "actual_rotation",
           "opening_delta", "steps", "status", "error_m")


class StallMemory:
    """Snapshot of the trace prefix through one stall, excluding the scorer and future turns."""

    def __init__(self, episode, transition):
        self.episode = Path(episode)
        self.frames = {}
        self.actions = []
        self.settle_gripper = False
        with (self.episode / "events.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                e = json.loads(line)
                if e["event"] == "frame":
                    if e["id"] == 0:
                        self.settle_gripper = e.get("settle_gripper", False)
                    s = e["state"]
                    step = s["step"]
                    if e["camera"] != "wrist" or type(step) is not int or step < 0:
                        raise ValueError("expected an indexed wrist frame")
                    self.frames[e["id"]] = (step, {k: s[k] for k in _STATE})
                elif e["event"] == "transition":
                    if e["id"] != len(self.actions):
                        raise ValueError("non-sequential action trace")
                    if e["before"] not in self.frames or e["after"] not in self.frames:
                        raise ValueError("missing endpoint")
                    self.actions.append((e["before"], e["after"], {k: e[k] for k in _ACTION}))
                    if e["id"] == transition:
                        if e["action"] != "move" or e["status"] != "stalled":
                            raise ValueError("expected a stalled move")
                        break
            else:
                raise ValueError("unknown transition")

    def sample(self, age):
        """Age 0 is the current endpoint, age 1 the state before this movement."""
        if type(age) is not int or not 0 <= age <= len(self.actions):
            raise ValueError("age outside this prefix")
        frame = self.actions[-age][0] if age else self.actions[-1][1]
        step, state = self.frames[frame]
        info = {"age": age, "state": state}
        if age > 1:
            info["action_from_this_frame"] = self.actions[-age][2]
        return info, (self.episode / "wrist.png" / f"{step:02d}.png").read_bytes()

    def packet(self, mode):
        if mode not in ("A", "B", "C"):
            raise ValueError("use A, B or C")
        frames, images = zip(*(self.sample(i) for i in ([0, 1] if mode == "B" else [0])))
        return {"last_motion": self.actions[-1][2], "images_in_order": list(frames)}, list(images)


class HistoryReader:
    """Optional C-only read tool. No paths, Python execution or robot operations."""

    def __init__(self, case):
        self.case = case
        self.requests = []

    def get_tools_spec(self):
        return [dict(name="read_history",
                     description=("Optionally inspect older wrist RGB and measured state. Age 1 is just "
                                  "before the last move. Higher ages go back one action each. Up to "
                                  f"three calls. Available ages 1 through {len(self.case.actions)}."),
                     input_schema={"type": "object", "properties": {
                         "ages": {"type": "array", "minItems": 1, "maxItems": 3,
                                  "items": {"type": "integer", "minimum": 1,
                                            "maximum": len(self.case.actions)}}},
                                   "required": ["ages"], "additionalProperties": False})]

    def read(self, ages):
        if len(self.requests) >= 3:
            raise ValueError("read limit")
        if (not isinstance(ages, list) or not 1 <= len(ages) <= 3
                or any(type(i) is not int or not 1 <= i <= len(self.case.actions) for i in ages)):
            raise ValueError("select one to three existing past ages")
        frames, images = zip(*(self.case.sample(age) for age in ages))
        self.requests.append(list(ages))
        return {"images_in_order": list(frames)}, list(images)

    def execute_tool(self, name, arguments):
        from pyrualean.arms import ArmResult

        if name != "read_history" or set(arguments) != {"ages"}:
            return ArmResult({"error": "unsupported request"})
        try:
            return ArmResult(*self.read(arguments["ages"]))
        except ValueError as exc:
            return ArmResult({"error": str(exc)})
