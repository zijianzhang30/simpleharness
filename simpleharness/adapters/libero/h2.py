"""Attach the five policy calls to an existing H2 Python Cell host."""

from dataclasses import dataclass, field
from io import BytesIO
from types import MappingProxyType, SimpleNamespace
import json
from math import isfinite

import numpy as np

from simpleharness.perception.geometry import Camera, Triangulation, triangulate


CAMERAS = ("agentview", "wrist")
PROPRIOCEPTION = ("step", "eef_pos", "eef_quat", "gripper_opening", "gripper_qpos",
                  "terminated", "truncated")


@dataclass(frozen=True)
class Frame:
    id: int
    camera: str
    step: int
    rgb: np.ndarray = field(repr=False)
    calibration: Camera
    robot_state: dict
    scene_revision: int


def read_depth(archive):
    with np.load(archive, allow_pickle=False) as layers:
        return layers["array" if "array" in layers.files else layers.files[0]]


def bind_h2(toolkit, *, allow_depth=False, cameras=CAMERAS, allow_inspection_motion=True, record=None):
    """Install per-episode bindings into H2's existing Python Cell namespace."""
    if "memory" in toolkit._globals:
        raise ValueError("bindings are already installed for this episode")
    robot = toolkit.robo
    frames, estimates, actions = {}, {}, []
    memory = {"frames": MappingProxyType(frames), "estimates": estimates, "actions": actions, "scene_revision": 0}
    scene_revision = 0

    def note(action, **fields):
        event = {"action": action, **fields}
        if record is not None:
            record(event.copy())
        return event

    def observe(camera=None):
        camera = cameras[0] if camera is None else camera
        if camera not in cameras:
            raise ValueError(f"available cameras: {', '.join(cameras)}")
        robot_state = robot.state()
        step = int(robot_state.step)
        image = np.array(robot.image(camera, resolution="low", step=step), copy=True)
        metadata = json.loads(robot.artifact(f"{camera}_metadata.json", step=step))
        calibration = Camera.from_h2(metadata)
        if image.shape != (calibration.height, calibration.width, 3):
            raise ValueError("RGB and camera calibration have different dimensions")
        image.setflags(write=False)
        state = {key: getattr(robot_state, key) for key in PROPRIOCEPTION if hasattr(robot_state, key)}
        frame = Frame(len(frames), camera, step, image, calibration, state, scene_revision)
        frames[frame.id] = frame
        note("observe", frame=frame.id, camera=camera, step=step,
             camera_origin=calibration.camera_to_world[:3, 3].tolist())
        return frame

    def pixel_to_3d(frame_id, pixel_rc, depth_m):
        return frames[frame_id].calibration.back_project(pixel_rc, depth_m)

    def measure_depth(frame_id, pixel_rc):
        if not allow_depth:
            note("depth_unavailable", frame=frame_id)
            return None
        frame = frames[frame_id]
        row, col = frame.calibration.check_pixel(pixel_rc)
        depth = read_depth(BytesIO(robot.artifact(f"{frame.camera}_depth.npz", step=frame.step)))
        if depth.shape != frame.rgb.shape[:2]:
            raise ValueError("depth and RGB have different dimensions")
        value = float(depth[int(row), int(col)])
        valid = isfinite(value) and value > 0
        note("measure_depth", frame=frame_id, pixel_rc=(row, col), depth_m=value if valid else None, valid=valid)
        return value if valid else None

    def locate(frame_a, pixel_a, frame_b, pixel_b, *, target=None):
        first, second = frames[frame_a], frames[frame_b]
        pixel_a = first.calibration.check_pixel(pixel_a)
        pixel_b = second.calibration.check_pixel(pixel_b)
        if first.scene_revision == scene_revision and second.scene_revision == scene_revision:
            result = triangulate(first.calibration, pixel_a, second.calibration, pixel_b)
        else:
            result = Triangulation(None, 0.0, reason="stale_observation")
        if target is not None and result.xyz is not None:
            estimates[target] = {"xyz": result.xyz, "scene_revision": scene_revision,
                                 "observations": ((frame_a, tuple(pixel_a)), (frame_b, tuple(pixel_b)))}
        note("triangulate", frames=(frame_a, frame_b), pixels_rc=(tuple(pixel_a), tuple(pixel_b)), xyz=result.xyz,
             reason=result.reason, angle_deg=result.angle_deg, reprojection_errors_px=result.reprojection_errors_px)
        return result

    def execute(action, operation, may_move_target, **parameters):
        nonlocal scene_revision
        if may_move_target:
            scene_revision += 1
            memory["scene_revision"] = scene_revision
        event = {"action": action, "parameters": parameters, "scene_revision": scene_revision}
        actions.append(event)
        inspection = action == "move" and not may_move_target
        try:
            result = operation(**parameters)
        except Exception:
            event["status"] = "error"
            note(action, outcome="error", inspection=inspection, scene_revision=scene_revision)
            raise
        event.update(status="returned", result=result)
        note(action, outcome="returned", inspection=inspection, scene_revision=scene_revision,
             steps=int(getattr(result, "steps_used", 0)), reached=getattr(result, "reached", None))
        return result

    def move(xyz, *, gripper, target_pitch=None, target_yaw=None, may_move_target=True):
        if not may_move_target and not allow_inspection_motion:
            raise ValueError("view-only motions are unavailable in this condition")
        return execute("move", robot.move_pose, may_move_target, xyz=xyz, gripper=gripper,
                       target_pitch=target_pitch, target_yaw=target_yaw)

    def gripper(command):
        return execute("gripper", robot.set_gripper, True, gripper=command)

    toolkit._globals.update(
        robo=SimpleNamespace(observe=observe, pixel_to_3d=pixel_to_3d, measure_depth=measure_depth,
                             move=move, gripper=gripper),
        memory=memory,
        triangulate_views=locate,
    )
    toolkit.images = "none"
    toolkit.feedback = "pure"
    return memory
