"""RGB and optional aligned optical depth for a dedicated H2 LIBERO episode."""

import json
from copy import deepcopy
from dataclasses import asdict, replace
from io import BytesIO
from pathlib import Path

import numpy as np

from simpleharness.feedback.diagnostics import DIAGNOSIS_HINT, EMBODIMENT_HINT, MEMORY_HINT, diagnose
from simpleharness.perception.geometry import Camera
from .h2 import read_depth
from simpleharness.feedback.progress import GRIP_LIMIT, GripperMonitor, ProgressMonitor
from .panda import PandaReach, PandaState, body_description
from .panda_model import panda_model
from .rgb import RobotState, bind_rgb
from simpleharness.core.retrieval import Retrieval
from simpleharness.perception.wrist_calibration import WristMount


def disable_depth(env_server):
    """Call in the simulator server before make_env()."""
    configure_depth(env_server, False)


def configure_depth(env_server, enabled):
    build = env_server.build_env_cfg

    def rgb_config(*args, **kwargs):
        cfg = build(*args, **kwargs)
        cfg.init_params.camera_depths = enabled
        return cfg

    env_server.build_env_cfg = rgb_config


def _metric_z(buffer, rgb_shape, meta):
    """Convert MuJoCo depth to metres, matching the vertical flip of the RGB."""
    z = np.asarray(buffer, dtype=np.float64)
    if z.shape == (*rgb_shape, 1):
        z = z[..., 0]
    if z.shape != rgb_shape:
        raise ValueError("missing or misaligned LIBERO depth buffer")
    near, far = (meta or {}).get("depth_near"), (meta or {}).get("depth_far")
    if near is None or far is None or not (0 < near < far and np.isfinite(far)):
        raise ValueError("valid depth clipping planes required")
    z = np.where((z >= 0) & (z < 1), z, np.nan)
    if not np.isfinite(z).any():
        raise ValueError("empty LIBERO depth buffer")
    return (near / (1.0 - z * (1.0 - near / far)))[::-1].astype(np.float32)


class _Readings:
    def __init__(self, calibrated, fixed_agentview=None, wrist_mount=None):
        self.joints = {}
        self.current = None
        self.fixed_agentview = fixed_agentview
        self.wrist_mount = wrist_mount
        self.calibrations = {} if calibrated else None

    def __call__(self, step):
        return self.joints.get(step)

    def camera(self, name, step):
        if self.fixed_agentview is not None and self.wrist_mount is None and name != "agentview":
            raise ValueError("3D projection is calibrated for agentview only")
        return self.calibrations[name, step]

    def birdview(self, step):
        if self.current is None or self.current[0] != step:
            raise ValueError("birdview only available at the current step")
        image = self.current[1].render_camera(camera_name="birdview", height=256, width=256, depth=False)
        return np.asarray(image)[::-1].copy()


def install_recorder(libero_tools, *, dual_rgb=False, aligned_depth=False, pixel_to_3d=False,
                     fixed_agentview=None, wrist_mount=None, mirror_agentview=False):
    """Install before host.boot() in an isolated episode. Keep the native step ledger."""
    if pixel_to_3d and not aligned_depth:
        raise ValueError("pixel_to_3d requires aligned depth")
    if fixed_agentview is not None and not (
            isinstance(fixed_agentview, Camera) and dual_rgb and pixel_to_3d):
        raise ValueError("fixed_agentview needs a Camera, dual RGB and pixel_to_3d")
    if wrist_mount is not None and (fixed_agentview is None or not isinstance(wrist_mount, WristMount)):
        raise ValueError("wrist_mount requires a WristMount and fixed_agentview")
    if mirror_agentview and not dual_rgb:
        raise ValueError("mirroring requires agentview")
    if fixed_agentview is not None:
        # Calibration captures stay in sensor orientation, including for legacy runs.
        if fixed_agentview.mirror_columns:
            raise ValueError("expected a native, unmirrored agentview calibration")
        if mirror_agentview:
            fixed_agentview = replace(fixed_agentview, mirror_columns=True)
    readings = _Readings(pixel_to_3d, fixed_agentview, wrist_mount)
    cameras = {"wrist": "robot0_eye_in_hand"}
    if dual_rgb:
        cameras["agentview"] = "agentview"

    def dump_state(primitives, env_state, log=None):
        env = primitives.env
        raw = env.raw_obs()
        if not aligned_depth and any(key.endswith("_depth") and raw[key] is not None for key in raw):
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
                mirror = mirror_agentview and name == "agentview"
                stride = -1 if mirror else 1
                env_state.save(name + ".png", rgb[::-1, ::stride], step=step)
                if aligned_depth:
                    meta = env.get_camera_meta(camera_name=sensor, height=int(rgb.shape[0]),
                                               width=int(rgb.shape[1]))
                    z = _metric_z(raw.get(sensor + "_depth"), rgb.shape[:2], meta)
                    if fixed_agentview is not None:
                        # Only near/far from the renderer are used for metric depth.
                        # Never substitute ground-truth wrist or agentview poses.
                        camera = fixed_agentview if name == "agentview" else None
                        if name == "wrist" and wrist_mount is not None:
                            # Bind historical pixels to the hand pose at exposure.
                            camera = wrist_mount.at(state["robot0_eef_pos"], state["robot0_eef_quat"])
                        if camera is not None:
                            if (camera.height, camera.width) != z.shape:
                                raise ValueError(f"{name} calibration resolution mismatch")
                            readings.calibrations[name, step] = camera
                    elif pixel_to_3d:
                        camera = Camera.from_h2(
                            dict(meta, width=rgb.shape[1], height=rgb.shape[0]))
                        readings.calibrations[name, step] = replace(camera, mirror_columns=True) if mirror else camera
                    env_state.save(name + "_depth.npz", z[:, ::stride], step=step)
                if step == 0:
                    high = env.render_camera(camera_name=sensor, height=1024, width=1024, depth=False)
                    env_state.save(name + "_high.png", np.asarray(high)[::-1, ::stride], step=step)
            readings.joints[step] = state.get("robot0_joint_pos")
            readings.current = (step, env)
        return env_state.get(step)

    libero_tools.dump_state = dump_state
    return readings


def toolkit_for(base, trace_path, *, joint_positions=None, memory_mode="M1", control_budget=None,
                libero_tools=None, position_tol=None, adaptive_motion=False, settle_gripper=True,
                describe_body=False, trajectory_motion=False, dual_rgb=False, segment_cells=False,
                robot_model=False, aligned_depth=False, pixel_to_3d=False, motion_diagnostics=False,
                adaptive_memory=False, recovery_birdview=False, cell_observations=None, enable_heightmap=True,
                confirm_open=False, world_marks=False, dry_run_moves=False, region_measure=False, planner=None,
                transport=False, aperture_control=False):
    if region_measure and not pixel_to_3d:
        raise ValueError("measure requires calibrated pixel_to_3d")
    if world_marks and not pixel_to_3d:
        raise ValueError("LIBERO world marks require calibrated pixel_to_3d")
    if dry_run_moves and not adaptive_motion:
        raise ValueError("dry runs require adaptive motion")
    if cell_observations is not None and (not dual_rgb or adaptive_memory):
        raise ValueError("paired Cells require both views and their own stall review")
    if pixel_to_3d and not (aligned_depth and callable(getattr(joint_positions, "camera", None))
                            and getattr(joint_positions, "calibrations", None) is not None):
        raise ValueError("pixel_to_3d requires aligned depth and the calibrated LIBERO recorder")
    if motion_diagnostics and not adaptive_motion:
        raise ValueError("motion diagnostics require adaptive motion")
    if recovery_birdview and not (adaptive_memory and callable(getattr(joint_positions, "birdview", None))):
        raise ValueError("recovery birdview requires adaptive memory and the LIBERO recorder")
    structure = panda_model() if robot_model else None
    if trajectory_motion and not adaptive_motion:
        raise ValueError("trajectory motion requires adaptive motion")
    if segment_cells and not (adaptive_motion and settle_gripper and libero_tools is not None
                              and hasattr(libero_tools.LiberoPrimitives, "set_gripper")):
        raise ValueError("segmented Cells require adaptive motion and monitored gripper feedback")
    if aperture_control and not (adaptive_motion and trajectory_motion and settle_gripper and not transport
                                 and libero_tools is not None and hasattr(libero_tools.LiberoPrimitives, "set_gripper")):
        raise ValueError("Aperture control requires the monitored Panda trajectory controller")
    if confirm_open and not (segment_cells or aperture_control):
        raise ValueError("opening confirmation requires monitored, segmented Cells")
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
        gripper_monitor = GripperMonitor(libero_tools.LiberoPrimitives, confirm_open=confirm_open,
                                         aperture_control=aperture_control)

    class RGBToolkit(base):
        def __init__(self, *args, initial_gripper=-1, **kwargs):
            super().__init__(*args, **kwargs)

            def record(event):
                # A stall may precede the first gripper action in the replay prefix.
                if event["event"] == "frame" and event["id"] == 0:
                    event["settle_gripper"] = gripper_monitor is not None
                    if confirm_open:
                        event["confirm_open"] = True
                    if pixel_to_3d and getattr(joint_positions, "fixed_agentview", None) is not None:
                        event["calibration"] = ("fixed_agentview_and_wrist"
                                                if getattr(joint_positions, "wrist_mount", None) is not None
                                                else "fixed_agentview")
                with Path(trace_path).open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(event | {"cell": self._cell_index}, allow_nan=False) + "\n")

            self._retrieval = Retrieval("M1" if cell_observations is not None else memory_mode, adaptive=adaptive_memory,
                                        birdview=joint_positions.birdview if recovery_birdview else None)
            self._record_rgb = record
            self._segment = []
            self._diagnostics = []

            def receive(history, frames):
                self._retrieval.observe(history, frames)
                t = history[-1]
                diag = getattr(t, "diagnostic", None)
                if diag is not None and (not t.reached or diag.possible_slip or
                                         (diag.margin_rad is not None and diag.margin_rad < .0873)):
                    report = dict(transition=t.id, **asdict(diag))
                    self._diagnostics.append(report)
                    record(dict(event="motion_diagnostic", **report))
                if segment_cells:
                    self._segment.append(t)

            def depth_reader(camera, step):
                data = self.robo.artifact(f"{camera}_depth.npz", step=step)
                return read_depth(BytesIO(data))

            memory = bind_rgb(
                self, record=record, control_steps=self.robo._backend.env_steps,
                depth_reader=depth_reader if aligned_depth else None,
                camera_reader=joint_positions.camera if pixel_to_3d else None,
                enable_heightmap=enable_heightmap, planner=planner, transport=transport,
                world_marks=world_marks, dry_run_moves=dry_run_moves, region_measure=region_measure,
                diagnose=diagnose if motion_diagnostics else None,
                joint_positions=joint_positions, on_transition=receive,
                dual_rgb=dual_rgb, segment_cells=segment_cells,
                preflight=PandaReach() if adaptive_motion else None, control_budget=control_budget,
                initial_gripper=initial_gripper, progress=progress, position_tol=position_tol,
                gripper_monitor=gripper_monitor, state_type=PandaState if describe_body else RobotState)
            if cell_observations is not None:
                cell_observations.start(self._globals["robo"], memory, record)
            if structure is not None:
                def read_model():
                    record(dict(event="robot_model_read"))
                    return deepcopy(structure)

                memory.robot_model = read_model

        def _feedback(self, before, extra):
            if self._diagnostics:
                extra = {"motion_diagnostics": self._diagnostics[-3:], **extra}
                self._diagnostics = []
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
            if cell_observations is not None:
                # The backend may end during a move. Keep its final receipt intact.
                last = extra.get("segment", {})
                if not (last.get("terminated") or last.get("truncated")):
                    extra["observation"] = cell_observations.feedback(
                        self._globals["robo"], self._globals["memory"], self._record_rgb, self._displayed)
            return super()._feedback(before, extra)

        def get_tools_spec(self):
            specs = super().get_tools_spec()
            for spec in specs:
                if spec["name"] == "python":
                    spec["description"] = ("Persistent Python Cell with robo, memory, look and np. "
                                           "Print or return feedback explicitly. Use look to select images.")
                    if cell_observations is not None:
                        spec["description"] = (
                            "Execute a persistent Python Cell with robo, memory, look and np. "
                            "Feedback includes measured state, recent transitions and the current RGB pair.")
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


MODEL_HINT = """
In your first Cell save body = memory.robot_model() for reuse. It returns a static Panda dict.
Parent-relative transforms (xyz metres, xyzw) follow link0 -> arm (7 hinges in joint_pos order)
-> hand -> mount -> eef -> grip_site. Each of the two fingers branches from mount (slides in
gripper_qpos order) -> tip -> pad (box half_size). Apply joint motion about or along local axis
after the fixed transform. Limits are in radians or metres. eef_pos tracks grip_site and eef_quat
tracks hand. Read current measurements separately with robo.state()."""


DEPTH_INFO = """
Each observed or saved frame f also has f.depth, a read-only float32 array aligned with f.rgb.
f.depth[row, col] is optical-axis depth in metres in that camera (NaN for missing data).
Use the 256x256 frame coordinates, not the initial high-resolution preview. Depth is relative
to the camera, not the gripper or world."""
DEPTH_HINT = DEPTH_INFO + " No camera intrinsics, extrinsics or 3D projection API."
WORLD_HINT = DEPTH_INFO + """
robo.pixel_to_3d(f.id, (row, col)) uses that saved frame's depth and camera pose.
Pass zero-based integer indices into f.rgb. Returns the visible surface (x, y, z) in metres
in the same world frame as robo.move, or None for missing depth. Camera matrices stay private."""


MEASURE_HINT = (
    "r=robo.measure(frame_id,(top,left,bottom,right),z_band=None) measures visible surfaces in a crop "
    "(bottom/right excluded), optionally filtered by world Z (min,max). Returns None below 5 points. "
    "r.center and r.size are midpoint and span of 5th–95th percentiles along world XYZ in metres. "
    "r.yaw is the main XY axis angle in radians mod pi or None. r.points is an Nx3 array. "
    "Background counts. For openings, measure opposing rims separately. A box inside may see the back wall.\n"
)


WORLD_MARKS_HINT = (
    "Before committing to a tight placement, check your planned point and exit on the saved images. "
    "look([global_id,wrist_id],world=[(x,y,z),...]) marks world points in cyan, even if occluded. "
    "Returns original (row,col) per frame per point, None outside the frame. Marks do not prove clearance.\n"
)
DRY_RUN_HINT = (
    "Compare candidate grasps, placements and exits before moving. "
    "q=robo.move(pose=goal,dry_run=True) checks endpoint IK only, using no control steps. "
    "q.ok means verified; q.status is verified, unreachable or ik_unverified. "
    "Use pose or delta alone. It does not check collisions or simulate a sequence.\n"
)


def prompt(task, *, steps, turns, seconds, position_tol=.012, encourage_loop=False, adaptive_motion=False,
           settle_gripper=True, describe_body=False, dual_rgb=False, segment_cells=False, robot_model=False,
           aligned_depth=False, pixel_to_3d=False, motion_diagnostics=False, embodiment=False,
           adaptive_memory=False, recovery_birdview=False, agentview_only=False, six_dof=False, paired_cells=False,
           mirror_agentview=False, enable_heightmap=True, show_motion_budget=False, world_marks=False, dry_run_moves=False, region_measure=False,
           layout_hint=False):
    if layout_hint and not (paired_cells and pixel_to_3d and aligned_depth):
        raise ValueError("layout hint requires paired Cells with calibrated RGB-D")
    if region_measure and not (paired_cells and pixel_to_3d):
        raise ValueError("measure requires paired Cells with calibrated pixel_to_3d")
    if world_marks and not (paired_cells and pixel_to_3d):
        raise ValueError("world marks require paired Cells with calibrated pixel_to_3d")
    if dry_run_moves and not (paired_cells and adaptive_motion):
        raise ValueError("dry runs require paired Cells with adaptive motion")
    if show_motion_budget and not (paired_cells and six_dof):
        raise ValueError("motion budget examples require paired Cells with trajectory tracking")
    if pixel_to_3d and not aligned_depth:
        raise ValueError("pixel_to_3d requires aligned depth")
    if agentview_only and not (dual_rgb and pixel_to_3d):
        raise ValueError("agentview-only calibration requires dual RGB and pixel_to_3d")
    if segment_cells and not (adaptive_motion and settle_gripper):
        raise ValueError("segmented Cells require adaptive motion and monitored gripper feedback")
    views = ("Initial high resolution images in order: agentview (fixed global RGB), wrist (hand RGB). "
             "Use the global view to plan travel and the wrist view for local alignment."
             if dual_rgb else "The initial image is high resolution.")
    if paired_cells:
        if not (dual_rgb and segment_cells) or adaptive_memory:
            raise ValueError("paired Cells require dual RGB and guarded segments without adaptive retrieval")
        views = "Images use a 256x256 raster, fixed agentview first and wrist second."
    else:
        views += " Subsequent frames use a 256x256 raster. You choose which to display."
    inputs = "agentview and wrist RGB" if dual_rgb else "wrist RGB"
    camera_help = ('robo.observe("agentview") uses the fixed camera. Each saved step has both views. '
                   'Transition before/after IDs refer to wrist frames. '
                   'Use memory.read(frame=t.after, camera="agentview") for the paired global frame.\n'
                   if dual_rgb else "")
    if mirror_agentview:
        camera_help += ("Use the initial fixed agentview for scene left/right. Columns increase to the right. "
                        "The wrist view moves with the hand. Use measured world XYZ for motion.\n")
    precision = (f"Absolute position tolerance is {position_tol:g} m. For delta use 20% of travel, bounded to 0.002..{position_tol:g} m. "
                 "Angle tolerance is 0.05 rad." if adaptive_motion else
                 f"H2 servo tolerances are {position_tol:g} m and 0.05 rad.")
    if six_dof and adaptive_motion:
        precision = precision.replace("Angle tolerance", "Five-value angle tolerance")
    grip_help = (f"Stationary gripper commands wait up to {GRIP_LIMIT} control steps for a stable gap. "
                 "Inspect settled, opening_m, holding (possible obstruction, False for likely empty, "
                 "None if uncertain) and control_steps_left. After settle_timeout, review feedback "
                 "before moving in a new Cell.\n" if settle_gripper else "")
    text = f"""Task: {task}
Control the simulated Panda through persistent Python cells. You have {inputs} and measured robot state.
{views}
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
    if six_dof:
        from simpleharness.manipulation.so3 import SIX_DOF_HINT
        text += SIX_DOF_HINT
    if paired_cells:
        from simpleharness.core.cells import CELL_HINT, LAYOUT_HINT
        text += CELL_HINT
        if layout_hint:
            text += LAYOUT_HINT
        if region_measure:
            text += MEASURE_HINT
        if world_marks:
            text += WORLD_MARKS_HINT
        if dry_run_moves:
            text += DRY_RUN_HINT
        if show_motion_budget:
            from simpleharness.manipulation.trajectory import motion_budget_hint
            text += motion_budget_hint()
    elif segment_cells:
        text += SEGMENT_HINT
    if robot_model:
        text += MODEL_HINT
    if aligned_depth:
        depth_hint = WORLD_HINT if pixel_to_3d else DEPTH_HINT
        if paired_cells:
            depth_hint = depth_hint.replace(", not the initial high-resolution preview", "")
            if pixel_to_3d and enable_heightmap:
                depth_hint += """
For placement, compare rims and dividers before release. h=robo.heightmap(f.id,(x,y),n=41,cell_m=.01)
uses saved depth around world XY. print(h) for a top view, h.xy(row,col) for world XY, h.z for
visible max Z in metres. Rows increase X, columns Y. Unknown (?/NaN) or low cells do not prove clearance."""
        text += depth_hint
        if agentview_only:
            text += "\nOnly agentview frames support 3D projection. Wrist frames have no calibrated pose."
    if motion_diagnostics:
        text += DIAGNOSIS_HINT
    if embodiment:
        text += EMBODIMENT_HINT
    if adaptive_memory:
        text += MEMORY_HINT
    if recovery_birdview:
        text += BIRDVIEW_HINT
    return text + ("\n" + LOOP_HINT if encourage_loop else "")


BIRDVIEW_HINT = """
Recovery feedback can also include a current overhead RGB image labelled birdview.
It is only displayed in feedback. It has no saved frame ID."""
