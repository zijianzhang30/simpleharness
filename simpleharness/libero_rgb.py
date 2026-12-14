"""Optional RGB-only integration for a dedicated H2 LIBERO episode process."""

import json
from pathlib import Path

import numpy as np

from .progress import GRIP_LIMIT, GripperMonitor, ProgressMonitor
from .panda import PandaReach, PandaState, body_description
from .rgb import RobotState, bind_rgb
from .retrieval import Retrieval


def disable_depth(env_server):
    """Call in the simulator server before make_env()."""
    build = env_server.build_env_cfg

    def rgb_config(*args, **kwargs):
        cfg = build(*args, **kwargs)
        cfg.init_params.camera_depths = False
        return cfg

    env_server.build_env_cfg = rgb_config


def install_recorder(libero_tools, *, dual_rgb=False):
    """Install before host.boot() in an isolated episode. Keep the native step ledger."""
    joints = {}
    cameras = {"wrist": "robot0_eye_in_hand"}
    if dual_rgb:
        cameras["agentview"] = "agentview"

    def dump_state(primitives, env_state, log=None):
        env = primitives.env
        raw = env.raw_obs()
        if any(key.endswith("_depth") and raw[key] is not None for key in raw):
            raise RuntimeError("RGB-only server required, call disable_depth before constructing LIBERO")
        fields = ("robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos", "robot0_joint_pos")
        state = {key: list(map(float, raw[key])) for key in fields if raw.get(key) is not None}
        for name, size in zip(fields[:3], (3, 4, 2)):
            if len(state.get(name, ())) != size or not np.isfinite(state[name]).all():
                raise ValueError(f"missing or invalid proprioception: {name}")
        log = log or {}
        with env_state.record_step(state=state, terminated=env.terminated, truncated=env.truncated,
                                   command=log.get("command"), result=log.get("result"),
                                   elapsed_s=log.get("elapsed_s"),
                                   extras={"task_language": env.get_task_language()}) as step:
            for name, sensor in cameras.items():
                rgb = np.asarray(raw[sensor + "_image"])
                env_state.save(name + ".png", rgb[::-1], step=step)
                if step == 0:
                    high = env.render_camera(camera_name=sensor, height=1024, width=1024, depth=False)
                    env_state.save(name + "_high.png", np.asarray(high)[::-1], step=step)
            joints[step] = state.get("robot0_joint_pos")
        return env_state.get(step)

    libero_tools.dump_state = dump_state
    return joints.get


def toolkit_for(base, trace_path, *, joint_positions=None, memory_mode="M1", control_budget=None,
                libero_tools=None, position_tol=None, adaptive_motion=False, settle_gripper=True,
                describe_body=False, trajectory_motion=False, dual_rgb=False, segment_cells=False):
    if trajectory_motion and not adaptive_motion:
        raise ValueError("trajectory motion requires adaptive motion")
    if segment_cells and not (adaptive_motion and settle_gripper and libero_tools is not None
                              and hasattr(libero_tools.LiberoPrimitives, "set_gripper")):
        raise ValueError("segmented Cells require adaptive motion and monitored gripper feedback")
    progress = None
    if adaptive_motion and (memory_mode != "M3" or joint_positions is None):
        raise ValueError("adaptive motion requires M3 and joint readings")
    if memory_mode == "M3":
        if libero_tools is None:
            raise ValueError("M3 requires the LIBERO tools module before host boot")
        progress = ProgressMonitor(libero_tools.LiberoPrimitives, adaptive=adaptive_motion,
                                   trajectory=trajectory_motion)
    gripper_monitor = None
    if settle_gripper and libero_tools is not None and hasattr(libero_tools.LiberoPrimitives, "set_gripper"):
        gripper_monitor = GripperMonitor(libero_tools.LiberoPrimitives)

    class RGBToolkit(base):
        def __init__(self, *args, initial_gripper=-1, **kwargs):
            super().__init__(*args, **kwargs)

            def record(event):
                # A stall may precede the first gripper action in the replay prefix.
                if event["event"] == "frame" and event["id"] == 0:
                    event["settle_gripper"] = gripper_monitor is not None
                with Path(trace_path).open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(event | {"cell": self._cell_index}, allow_nan=False) + "\n")

            self._retrieval = Retrieval(memory_mode)
            self._record_rgb = record
            self._segment = []

            def receive(history, frames):
                self._retrieval.observe(history, frames)
                if segment_cells:
                    t = history[-1]
                    self._segment.append(t)

            bind_rgb(self, record=record, control_steps=self.robo._backend.env_steps,
                     joint_positions=joint_positions, on_transition=receive,
                     dual_rgb=dual_rgb, segment_cells=segment_cells,
                     preflight=PandaReach() if adaptive_motion else None, control_budget=control_budget,
                     initial_gripper=initial_gripper, progress=progress, position_tol=position_tol,
                     gripper_monitor=gripper_monitor, state_type=PandaState if describe_body else RobotState)

        def _feedback(self, before, extra):
            if self._segment:
                records, self._segment = self._segment, []
                last = records[-1]
                actions = [dict(id=t.id, action=t.action, status=t.status, steps=t.steps,
                                ok=t.ok, holding=t.holding, after=t.after) for t in records]
                segment = dict(actions=actions, paused=not last.ok)
                # The environment can stop mid-move, even with status="not_reached".
                # Expose the stop independently. Only the host scores success.
                if last.terminated or last.truncated:
                    segment.update(terminated=last.terminated, truncated=last.truncated,
                                   next="Episode ended. Call finish now. Do not issue another action.")
                self._record_rgb(dict(event="segment", **segment))
                extra = {"segment": segment, **extra}
            # H2 can report a controller error at the horizon before setting truncated.
            used = None
            if control_budget is not None and self._retrieval.pending is not None:
                used = self.robo._backend.env_steps()
                if used is not None and used >= control_budget:
                    self._record_rgb({"event": "retrieval_suppressed", "reason": "control_budget"})
                    self._retrieval.pending = None
            evidence = self._retrieval.flush(self._displayed, self._record_rgb)
            if evidence:
                if evidence["reason"] in ("stalled", "gripper_settle_timeout"):
                    evidence["motion_paused_until_next_cell"] = True
                    if control_budget is not None and used is not None:
                        evidence["control_steps_left"] = control_budget - used
                extra = {"interaction_memory": evidence, **extra}
            return super()._feedback(before, extra)

        def get_tools_spec(self):
            specs = super().get_tools_spec()
            for spec in specs:
                if spec["name"] == "python":
                    spec["description"] = ("Persistent Python Cell with robo, memory, look and np. "
                                           "Print or return feedback explicitly. Use look to select images.")
                    if segment_cells:
                        spec["description"] += " Group compatible actions in one Cell. Continue only if t.ok."
            return specs

    return RGBToolkit


LOOP_HINT = ("When useful, write a short bounded feedback loop inside a Python Cell to check the actual "
             "outcome of each move and adjust or stop before returning control.\n")

SEGMENT_HINT = """
Write each Cell as a short action segment. When the next targets are already clear, execute 2-4
compatible moves or gripper actions together. Combine translation and rotation when the path is clear.
Check each transition before continuing, e.g. t = robo.move(pose=p1) then
if t.ok: t = robo.move(pose=p2)
t.ok requires a reached move or settled gripper (holding=True for a stationary close), a live episode
and remaining steps. False pauses further motion in this Cell. Check holding separately when carrying,
including during moves with grip. Stop earlier if uncertain, clearance changes, or you need visual feedback.
The Cell returns a compact segment receipt. Select images with look at decision points. You only see
them after the Cell returns. Avoid extra stops to re-observe a known view."""


def prompt(task, *, steps, turns, seconds, position_tol=.012, encourage_loop=False, adaptive_motion=False,
           settle_gripper=True, describe_body=False, dual_rgb=False, segment_cells=False):
    if segment_cells and not (adaptive_motion and settle_gripper):
        raise ValueError("segmented Cells require adaptive motion and monitored gripper feedback")
    views = ("Initial high resolution images in order: agentview (fixed global RGB), wrist (hand RGB). "
             "Use the global view to plan travel and the wrist view for local alignment."
             if dual_rgb else "The initial image is high resolution.")
    inputs = "agentview and wrist RGB" if dual_rgb else "wrist RGB"
    camera_help = ('robo.observe("agentview") uses the fixed camera. Each saved step has both views. '
                   'Transition before/after IDs refer to wrist frames. '
                   'Use memory.read(frame=t.after, camera="agentview") for the paired global frame.\n'
                   if dual_rgb else "")
    precision = (f"Absolute position tolerance is {position_tol:g} m. For delta use 20% of travel, bounded to 0.002..{position_tol:g} m. "
                 "Angle tolerance is 0.05 rad." if adaptive_motion else
                 f"H2 servo tolerances are {position_tol:g} m and 0.05 rad.")
    grip_help = (f"Stationary gripper commands wait up to {GRIP_LIMIT} control steps for a stable gap. "
                 "Inspect settled, opening_m, holding (possible obstruction, False for likely empty, "
                 "None if uncertain) and control_steps_left. After settle_timeout, review feedback "
                 "before moving in a new Cell.\n" if settle_gripper else "")
    text = f"""Task: {task}
Control the simulated Panda through persistent Python cells. You have {inputs} and measured robot state.
{views} Subsequent frames use a 256x256 raster. You choose which to display.
Use only the documented API, NumPy and local computations. No camera parameters, external perception,
object states, files or simulator internals. Variables and functions persist for this episode.
robo.state() gives step, eef_pos (world xyz metres, +z up), eef_quat (xyzw), eef_pitch (0 down),
eef_yaw, joint_pos if available, gripper_qpos, gripper_opening (metres), terminated and truncated.
{body_description() if describe_body else ""}f = robo.observe("wrist") returns an object with f.id, f.time_s, f.rgb and f.state. It does not display the image.
{camera_help}robo.move(pose=[x,y,z]) or robo.move(delta=[dx,dy,dz]) moves in world axes, holding the gripper command.
Optionally append pitch and yaw in radians, absolute for pose and increments for delta.
Use small safe motions within workspace, at most 0.30 m planar travel per command. Check feedback.
{precision} robo.gripper(+1) closes, robo.gripper(-1) opens.
Both actions automatically save before and after frames and return a transition with their IDs, status,
steps, actual_delta (world xyz), actual_rotation (xyzw), opening_delta, reached, error_m, terminated and
truncated. A gripper command alone does not establish grasp success.
{grip_help}memory.read(i=-1) returns a transition. memory.read(frame=id) returns a saved observation.
memory.search(frame=None, action=None, since=None, until=None) filters transitions by endpoint ID,
action ('move' or 'gripper') and episode seconds. Use memory.model_state as your own writable dict.
look(id) or look([id1,id2], crop=(top,left,bottom,right), zoom=2, marks=[(row,col)]) displays saved RGB.
Crop, integer zoom 1..8 and red marks in original pixel coordinates are optional. Bottom and right excluded.
Use finish when terminated, truncated, or unable to progress. Budget: {steps} control steps,
{turns} Python calls, {seconds} seconds."""
    if adaptive_motion:
        text += """
Optional move keywords: speed=0.1..1 scales command limits (default 1), grip=+1/-1 starts closing/opening
with motion and persists. Zero steps leave the previous command unchanged. Use gripper for stationary changes.
Motion feedback includes tolerance_m, control_steps_left, blocked (low progress, contact unknown), and
holding (finger gap suggests an obstruction, False for likely empty, None if uncertain). Verify with RGB.
Preflight status unreachable or ik_unverified means zero motion. IK does not check clearance.
After stalled, review feedback and use another Cell for motion."""
    if segment_cells:
        text += SEGMENT_HINT
    return text + ("\n" + LOOP_HINT if encourage_loop else "")
