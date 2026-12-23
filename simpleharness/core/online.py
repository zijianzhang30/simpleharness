"""Wrist-only A/B/C/D policy conditions for the H2 LIBERO-PRO host."""

import json
from math import dist, isfinite
from pathlib import Path

from simpleharness.adapters.libero.h2 import bind_h2, read_depth


METHODS = {
    "A": ("native",),
    "B": ("triangulation",),
    "C": ("depth",),
    "D": ("native", "triangulation", "depth"),
}

NATIVE = "Estimate each target from one wrist RGB view and its calibration."
ACTIVE = (
    "Choose when and where to obtain another view yourself. For a free-space camera shift, call "
    "robo.move(xyz, gripper=..., may_move_target=False, target_pitch=..., target_yaw=...). Use actual "
    "camera translation and maintain sight of the same stationary physical feature. Observe again, then "
    "use triangulate_views(first.id, first_pixel, second.id, second_pixel). If it returns a reason "
    "instead of xyz, judge whether to take another observation."
)
DEPTH = "Measure a chosen pixel using robo.measure_depth(frame.id, pixel_rc), then call robo.pixel_to_3d."
POLICIES = {
    "A": NATIVE,
    "B": "Use two wrist views and a valid triangulation for metric target locations. " + ACTIVE,
    "C": "Use measured depth for metric target locations. " + DEPTH,
    "D": ("Decide which strategy to use for each target. Native option: " + NATIVE
          + " Active geometry option: " + ACTIVE + " Measured depth option: " + DEPTH),
}


def prompt(group, task, *, steps, turns, seconds):
    return "\n\n".join((
        f"Task: {task}",
        "Control the Panda through persistent Python cells. The initial image and all subsequent RGB "
        "observations come from one wrist camera. Use f = robo.observe() and display(f.rgb). Each frame "
        "contains id, calibration (intrinsics and camera_to_world), and robot_state with measured eef_pos. "
        "History is in memory['frames']. Coordinates use meters in the simulator world, angles in radians, "
        "and zero-based image (row, column).",
        POLICIES[group],
        "Before the first manipulation contact, record your actionable target estimate using "
        "report_localization(frame.id, pixel_rc, xyz, method=...). For triangulation use the first view and "
        "its matching pixel. Available method label(s): " + ", ".join(METHODS[group]) + ".",
        "robo.move(xyz, gripper=...) uses the existing H2 controller. The gripper command is -1 open or +1 "
        "closed. Use ordinary moves for manipulation and refresh observations when objects may have moved. "
        "The simulator checks task success. End the episode with finish when appropriate.",
        f"Budget: {steps} control steps, up to {turns} tool turns, {seconds} seconds.",
    ))


def toolkit_for(base, group, trace_path):
    """Bind a condition without replacing the H2 Cell host or controller."""
    methods = METHODS[group]

    class OnlineToolkit(base):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            geometry = []

            def record(event):
                if event["action"] in ("triangulate", "measure_depth"):
                    geometry.append(event)
                with Path(trace_path).open("a") as stream:
                    stream.write(json.dumps(event | {"cell": self._cell_index}) + "\n")

            memory = bind_h2(self, allow_depth="depth" in methods, cameras=("wrist",),
                             allow_inspection_motion="triangulation" in methods, record=record)
            if "triangulation" not in methods:
                self._globals.pop("triangulate_views")

            def report_localization(frame_id, pixel_rc, xyz, *, method):
                if method not in methods:
                    raise ValueError(f"available method labels: {', '.join(methods)}")
                frame = memory["frames"][frame_id]
                if frame.scene_revision != memory["scene_revision"]:
                    raise ValueError("report a target from the current scene revision")
                pixel = frame.calibration.check_pixel(pixel_rc)
                point = tuple(map(float, xyz))
                if len(point) != 3 or not all(map(isfinite, point)):
                    raise ValueError("xyz must contain three finite coordinates")
                if method == "triangulation" and not any(
                    e["action"] == "triangulate" and e["xyz"] is not None and e["frames"][0] == frame_id
                    and e["pixels_rc"][0] == pixel and dist(e["xyz"], point) < 1e-5 for e in geometry
                ):
                    raise ValueError("report the calibrated result and first pixel of a valid triangulation")
                if method == "depth" and not any(
                    e["action"] == "measure_depth" and e["valid"] and e["frame"] == frame_id
                    and e["pixel_rc"] == pixel
                    and dist(frame.calibration.back_project(pixel, e["depth_m"]), point) < 1e-5 for e in geometry
                ):
                    raise ValueError("report the XYZ from a valid measurement at the same pixel")
                record({"action": "localization", "frame": frame_id, "step": frame.step,
                        "pixel_rc": pixel, "xyz": point, "method": method})

            self._globals["report_localization"] = report_localization

    return OnlineToolkit


def score_trace(output):
    """Score the first target estimate against the archived surface at its anchor pixel."""
    from simpleharness.perception.geometry import Camera

    trace = output / "simpleharness-events.jsonl"
    events = [json.loads(line) for line in trace.read_text().splitlines()] if trace.is_file() else []
    observations = [e for e in events if e["action"] == "observe"]
    estimate = next((e for e in events if e["action"] == "localization"), None)
    depth_calls = [e for e in events if e["action"] == "measure_depth"]
    inspection_moves = [e for e in events if e["action"] == "move" and e.get("inspection")]
    result = {
        "wrist_observations": len(observations),
        "distinct_wrist_steps": len({e["step"] for e in observations}),
        "inspection_moves": len(inspection_moves),
        "inspection_steps": sum(e.get("steps", 0) for e in inspection_moves),
        "depth_calls": len(depth_calls),
        "triangulations": sum(e["action"] == "triangulate" for e in events),
        "valid_triangulations": sum(e["action"] == "triangulate" and e["reason"] is None for e in events),
        "reported_localizations": sum(e["action"] == "localization" for e in events),
        "first_localization": estimate,
        "first_anchor_surface_error_cm": None,
    }
    if estimate is not None:
        step = f"{estimate['step']:02d}"
        depth_path = output / "wrist_depth.npz" / f"{step}.npz"
        camera_path = output / "wrist_metadata.json" / f"{step}.json"
        if depth_path.is_file() and camera_path.is_file():
            camera = Camera.from_h2(json.loads(camera_path.read_text()))
            row, col = map(int, estimate["pixel_rc"])
            depth = float(read_depth(depth_path)[row, col])
            if isfinite(depth) and depth > 0:
                result["first_anchor_surface_error_cm"] = 100 * dist(
                    estimate["xyz"], camera.back_project(estimate["pixel_rc"], depth))
    return result
