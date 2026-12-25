"""Episode-local interaction history for H2 RGB Cells."""

from dataclasses import asdict, dataclass, field, replace
from math import atan2, cos, dist, isfinite, sin
from operator import index
from time import monotonic
from types import SimpleNamespace
from typing import Callable

import numpy as np

from simpleharness.feedback.progress import GAP_WINDOW, estimate_holding, gripper_settled
from simpleharness.perception.heightmap import heightmap as project_heightmap
from simpleharness.manipulation.planning import PlanRejected
from simpleharness.core.phases import LIMIT, PhaseQueue
from simpleharness.manipulation.trajectory import FlightRejected, check_flight
from simpleharness.manipulation import so3


@dataclass(frozen=True, slots=True)
class RobotState:
    step: int
    eef_pos: tuple
    eef_quat: tuple
    eef_pitch: float
    eef_yaw: float
    joint_pos: tuple | None
    gripper_qpos: tuple
    gripper_opening: float
    terminated: bool
    truncated: bool

    @property
    def pose6(self):
        return (*self.eef_pos, *so3.angles(so3.measured(self.eef_quat)))


@dataclass(frozen=True, slots=True)
class Observation:
    id: int
    camera: str
    time_s: float
    state: RobotState
    rgb: np.ndarray = field(repr=False, compare=False)


@dataclass(frozen=True, slots=True)
class DepthObservation(Observation):
    """Opt-in aligned optical depth. Keep array metadata local to each read."""

    _depth: np.ndarray = field(repr=False, compare=False)
    _log_read: Callable[[], None] = field(repr=False, compare=False)

    @property
    def depth(self):
        self._log_read()
        return self._depth.view()


@dataclass(frozen=True, slots=True)
class Transition:
    id: int
    time_s: float
    before: int
    after: int | None
    action: str
    relative: bool
    request: tuple
    target: tuple
    gripper_command: float
    actual_delta: tuple | None
    actual_rotation: tuple | None
    opening_delta: float | None
    steps: int | None
    status: str
    reached: bool | None
    error_m: float | None
    terminated: bool | None
    truncated: bool | None
    error: str | None

    @property
    def ok(self):
        """Local continuation gate, never a task score or proof of a grasp."""
        if (self.terminated or self.truncated or self.error or self.after is None
                or getattr(self, "control_steps_left", None) == 0):
            return False
        if self.action == "move":
            return self.status == "reached" and bool(self.reached)
        if -1 < self.gripper_command < 1:
            # A partial position is never evidence of grasping an object.
            gap = getattr(self, "opening_m", None)
            target = .008 * round(5 * (1 - self.gripper_command))
            return (self.status == "commanded" and getattr(self, "settled", None) is True
                    and gap is not None and abs(gap - target) <= .004)
        return (self.status == "commanded" and getattr(self, "settled", None) is True
                and (self.gripper_command == -1 or getattr(self, "holding", None) is True))


@dataclass(frozen=True, slots=True)
class MotionTransition(Transition):
    tolerance_m: float | None
    speed: float | None
    preflight: str | None
    blocked: bool
    holding: bool | None
    control_steps_left: int | None
    settled: bool | None = None
    opening_m: float | None = None
    orientation_error_rad: float | None = field(default=None, kw_only=True)
    orientation_tolerance_rad: float | None = field(default=None, kw_only=True)


@dataclass(frozen=True, slots=True, kw_only=True)
class DiagnosedMotion(MotionTransition):
    diagnostic: object | None


def _grip(command):
    if not np.isscalar(command) or isinstance(command, (bool, np.bool_)) or command not in (-1, 1):
        raise ValueError("use -1 (open) or +1 (close)")
    return int(command)


def _vector(values, lengths):
    if isinstance(values, (str, bytes)):
        raise ValueError("expected a numeric vector")
    v = tuple(float(x) for x in values)
    if len(v) not in lengths or not all(map(isfinite, v)):
        raise ValueError(f"expected finite vector of length in {lengths}")
    return v


def _rotation(before, after):
    # World-frame relative quaternion, xyzw, q_after * conjugate(q_before).
    a, b = np.asarray(before), np.asarray(after)
    vector = a[3] * b[:3] - b[3] * a[:3] + np.cross(a[:3], b[:3])
    q = np.append(vector, a @ b)
    q /= np.linalg.norm(q)
    return tuple(map(float, -q if q[3] < 0 else q))


@dataclass(frozen=True, slots=True)
class ReachCheck:
    """Endpoint IK only. A positive answer says nothing about clearance."""
    status: str
    target: tuple

    @property
    def ok(self):
        return self.status == "verified"

    def __bool__(self):
        return self.ok


def _view(rgb, crop, zoom, marks, projected=()):
    height, width = rgb.shape[:2]
    r, c, end_r, end_c = (0, 0, height, width) if crop is None else map(index, crop)
    if not (0 <= r < end_r <= height and 0 <= c < end_c <= width):
        raise ValueError("crop must be inside the frame, with exclusive bottom/right")
    zoom = index(zoom)
    if not 1 <= zoom <= 8 or (end_r - r) * (end_c - c) * zoom**2 > 4194304:
        raise ValueError("zoom must be 1..8 and output at most 4 megapixels")
    image = rgb[r:end_r, c:end_c].copy()
    for row, col in marks:
        y, x = index(row) - r, index(col) - c
        if not (0 <= y < len(image) and 0 <= x < image.shape[1]):
            raise ValueError("mark outside crop")
        image[y, max(0, x - 3):x + 4] = (255, 0, 0)
        image[max(0, y - 3):y + 4, x] = (255, 0, 0)
    for point in projected:
        if point is None:
            continue
        y, x = point[0] - r, point[1] - c
        if 0 <= y < len(image) and 0 <= x < image.shape[1]:
            image[y, max(0, x - 4):x + 5] = (0, 255, 255)
            image[max(0, y - 4):y + 5, x] = (0, 255, 255)
    return image if zoom == 1 else image.repeat(zoom, axis=0).repeat(zoom, axis=1)


def _vertical_lift(state, target, relative):
    """Check the commanded lift against the settled grasp, including wrapped angles."""
    if len(target) not in (3, 5):
        return False
    # Absolute poses may repeat the approach coordinates. Allow small
    # residuals after closing, but do not permit a deliberate relative turn.
    if len(target) == 5:
        for a, b in zip(target[3:], (state.eef_pitch, state.eef_yaw)):
            if abs(atan2(sin(a-b), cos(a-b))) > (1e-6 if relative else .02):
                return False
    return (dist(state.eef_pos[:2], target[:2]) <= (1e-6 if relative else .003)
            and .06-1e-6 <= target[2]-state.eef_pos[2] <= .20+1e-6)


def bind_rgb(toolkit, *, record=None, control_steps=None, joint_positions=None, initial_gripper=-1,
             on_transition=None, progress=None, position_tol=None, preflight=None, control_budget=None,
             gripper_monitor=None, state_type=RobotState, dual_rgb=False, segment_cells=False,
             depth_reader=None, camera_reader=None, diagnose=None, enable_heightmap=True,
             world_marks=False, dry_run_moves=False, region_measure=False, planner=None,
             transport=False):
    """Bind once to a fresh H2 cells host. The host owns the controller and safety limits."""
    if region_measure and not (callable(camera_reader) and callable(depth_reader)):
        raise ValueError("measure requires a calibrated depth frame")
    if world_marks and not callable(camera_reader):
        raise ValueError("world marks require a calibrated camera")
    if dry_run_moves and not callable(preflight):
        raise ValueError("dry runs require a reach check")
    if camera_reader is not None and not (callable(camera_reader) and (world_marks or callable(depth_reader))):
        raise ValueError("pixel_to_3d requires depth and calibration readers")
    if "memory" in toolkit._globals or getattr(toolkit, "arm", "cells") != "cells":
        raise ValueError("expected a fresh cells host")
    if initial_gripper not in (-1, 1):
        raise ValueError("initial_gripper must match the host's reset command")
    if position_tol is not None and (isinstance(position_tol, bool) or not 0 < position_tol <= .012):
        raise ValueError("position_tol must be in (0, 0.012] metres")
    tolerance = .012 if position_tol is None else float(position_tol)
    servo_options = {} if position_tol is None else {"tol": tolerance}
    robot = toolkit.robo
    if control_steps is None:
        control_steps = getattr(getattr(robot, "_backend", None), "env_steps", None)
    adaptive = preflight is not None
    if adaptive and not (callable(preflight) and callable(control_steps) and getattr(progress, "adaptive", False)):
        raise ValueError("adaptive motion requires a reach check, step counter and adaptive monitor")
    planning_ready = (adaptive and getattr(progress, "trajectory", False)
                      and dual_rgb and camera_reader and depth_reader and segment_cells)
    if planner is not None and not planning_ready:
        raise ValueError("planner requires paired calibrated RGB-D and segmented trajectory control")
    if transport and (planner is None or gripper_monitor is None):
        raise ValueError("transport requires a planner and monitored gripper")
    cup_mode = False
    object_mode = wrist_mode = transport
    history = None

    def install_planner(candidate, *, lifted_cup=False, lifted_object=False, wrist_fusion=False):
        # Host-only. A scripted simulation can start planning after its contact
        # and lift setup. Never swap back to the servo after a refusal.
        nonlocal planner, cup_mode, object_mode, wrist_mode
        if planner is not None or candidate is None or (lifted_cup and lifted_object):
            raise ValueError("expected a single motion planner")
        if wrist_fusion and not lifted_object:
            raise ValueError("wrist fusion requires lifted-object planning")
        planner, cup_mode, object_mode, wrist_mode = candidate, lifted_cup, lifted_object, wrist_fusion

    if planner is None and planning_ready:
        toolkit._install_motion_planner = install_planner
    if gripper_monitor is not None and not callable(control_steps):
        raise ValueError("gripper monitoring requires a step counter")
    start = monotonic()
    frames, by_step, transitions = {}, {}, []
    cameras = ("wrist", "agentview") if dual_rgb else ("wrist",)
    held = int(initial_gripper)
    fault = False
    paused_cell = None

    def note(event, **details):
        if record is not None:
            record({"event": event, **details})

    def state():
        s = robot.state()
        step = int(s.step)
        joints = joint_positions(step) if joint_positions else getattr(s, "joint_pos", None)
        q = _vector(s.eef_quat, (4,))
        if step < 0 or abs(np.linalg.norm(q) - 1) > 0.01:
            raise ValueError("missing recorded step or invalid orientation")
        pitch, yaw, gap = _vector((s.eef_pitch, s.eef_yaw, s.gripper_opening), (3,))
        return state_type(step, _vector(s.eef_pos, (3,)), q, pitch, yaw,
                          None if joints is None else _vector(joints, range(1, 33)),
                          _vector(s.gripper_qpos, (2,)), gap, bool(s.terminated), bool(s.truncated))

    def capture(s, camera="wrist"):
        if camera not in cameras:
            raise ValueError(f"available RGB cameras: {', '.join(cameras)}")
        if s.step in by_step:
            frame = by_step[s.step][camera]
            if frame.state != s:
                raise RuntimeError("backend reused a recorded step with a different state")
            return frame
        # Stage both views before publishing either one. Endpoints keep wrist IDs.
        group = {}
        stamp = monotonic() - start
        for name in cameras:
            image = np.asarray(robot.image(name, resolution="low", step=s.step))
            if image.ndim != 3 or image.shape[2] != 3 or not image.size or image.dtype != np.uint8:
                raise ValueError(f"expected uint8 {name} RGB")
            rgb = np.frombuffer(image.tobytes(), dtype=np.uint8).reshape(image.shape)
            args = (len(frames) + len(group), name, stamp, s, rgb)
            if depth_reader is None:
                group[name] = Observation(*args)
            else:
                depth = np.asarray(depth_reader(name, s.step), dtype=np.float32)
                if depth.shape != rgb.shape[:2]:
                    raise ValueError(f"{name} depth and RGB have different dimensions")
                depth = np.where(np.isfinite(depth) & (depth > 0), depth, np.float32(np.nan))
                z = np.frombuffer(depth.tobytes(), dtype=np.float32).reshape(depth.shape)
                def log_read(frame_id=args[0], camera_name=name, step=s.step):
                    note("depth_read", frame=frame_id, camera=camera_name, step=step)

                group[name] = DepthObservation(*args, z, log_read)
        by_step[s.step] = group
        for f in group.values():
            frames[f.id] = f
            note("frame", id=f.id, time_s=f.time_s, camera=f.camera, state=asdict(s))
        return group[camera]

    def snapshot(frame):
        # Isolate mutable ndarray metadata (shape, strides) as well as its bytes.
        if isinstance(frame, DepthObservation):
            return replace(frame, rgb=frame.rgb.view(), _depth=frame._depth.view())
        return replace(frame, rgb=frame.rgb.view())

    def observe(camera="wrist"):
        frame = capture(state(), camera)
        note("observe", frame=frame.id)
        return snapshot(frame)

    def calibrated_frame(frame_id):
        if isinstance(frame_id, (bool, np.bool_)):
            raise TypeError("frame ID must be an integer")
        frame_id = index(frame_id)
        if frame_id not in frames:
            raise ValueError("unknown frame ID")
        f = frames[frame_id]
        cam = camera_reader(f.camera, f.state.step)
        if (cam.height, cam.width) != f.rgb.shape[:2]:
            raise ValueError("camera calibration and frame dimensions differ")
        return f, cam

    def measure(frame_id, box, *, z_band=None):
        from simpleharness.perception.measure import measure_region
        f, cam = calibrated_frame(frame_id)
        box, band, region = measure_region(cam, f._depth, box, z_band)
        note("measure", frame=f.id, camera=f.camera, step=f.state.step, box=box, z_band=band,
             n=len(region.points) if region else 0, center=region and region.center,
             size=region and region.size, yaw=region and region.yaw)
        return region

    def layout(frame_id, box):
        from simpleharness.perception.compartments import compartments
        f, cam = calibrated_frame(frame_id)
        result = compartments(cam, f._depth, box)
        note("compartments", frame=f.id, camera=f.camera, step=f.state.step,
             box=result['box_rc'], count=len(result['openings']))
        return result

    def panel_geometry(frame_id, box):
        from simpleharness.perception.panel import panel
        f, cam = calibrated_frame(frame_id)
        result = panel(cam, f._depth, box)
        note("panel", frame=f.id, camera=f.camera, step=f.state.step, **result)
        return result

    def heightmap(frame_id, center_xy, *, n=41, cell_m=.01):
        f, cam = calibrated_frame(frame_id)
        grid = project_heightmap(cam, f._depth, center_xy, n=n, cell_m=cell_m)
        note("heightmap", frame=f.id, camera=f.camera, step=f.state.step,
             center_xy=grid.center_xy, n=len(grid.z), cell_m=grid.cell_m,
             observed=int(np.isfinite(grid.z).sum()))
        return grid

    def pixel_to_3d(frame_id, pixel_rc):
        """Return a visible surface point in the motion frame, using the saved pose."""
        row, col = pixel_rc
        if any(isinstance(x, (bool, np.bool_)) for x in (row, col)):
            raise TypeError("pixel indices must be integers")
        row, col = map(index, (row, col))
        f, cam = calibrated_frame(frame_id)
        cam.check_pixel((row, col))
        depth = float(f._depth[row, col])
        xyz = cam.back_project((row, col), depth) if np.isfinite(depth) else None
        note("pixel_to_3d", frame=f.id, camera=f.camera, step=f.state.step,
             pixel_rc=(row, col), depth_m=depth if xyz is not None else None, xyz=xyz)
        return xyz

    def project_marks(frame_id, points):
        _, cam = calibrated_frame(frame_id)
        pixels = []
        for xyz in points:
            try:
                row, col, _ = cam.project(xyz)
            except ValueError:  # Camera.project rejects points behind the image plane.
                pixels.append(None)
                continue
            if -.5 <= row < cam.height - .5 and -.5 <= col < cam.width - .5:
                pixels.append((int(row + .5), int(col + .5)))
            else:
                pixels.append(None)
        return tuple(pixels)

    def look(ids, *, crop=None, zoom=1, marks=(), world=None):
        ids = [ids] if isinstance(ids, (int, np.integer)) else list(ids)
        ids = [index(i) for i in ids]
        if not 1 <= len(ids) <= 8:
            raise ValueError("select 1..8 frame IDs")
        marks = tuple(marks)
        crop = None if crop is None else tuple(crop)
        if world is not None:
            if not world_marks:
                raise ValueError("world marks are disabled")
            points = tuple(_vector(p, (3,)) for p in world)
            if not 1 <= len(points) <= 32:
                raise ValueError("select 1..32 world points")
            pixels = tuple(project_marks(i, points) for i in ids)
        else:
            pixels = ((),) * len(ids)
        views = [_view(frames[i].rgb, crop, zoom, marks, xy) for i, xy in zip(ids, pixels)]
        for view in views:
            toolkit._display(view)
        note("look", frames=ids, latest=len(frames) - 1)
        if world is not None:
            note("world_marks", frames=ids, points=points, pixels=pixels)
            return pixels

    def read(i=-1, *, frame=None, camera=None):
        if frame is not None:
            if i != -1:
                raise ValueError("select a transition or a frame")
            saved = frames[index(frame)]
            item = snapshot(saved if camera is None else capture(saved.state, camera))
            note("read", frame=item.id, latest=len(frames) - 1)
        elif camera is not None:
            raise ValueError("camera requires a frame ID")
        else:
            item = transitions[index(i)]
            note("read", transition=item.id)
        return item

    def search(*, frame=None, action=None, since=None, until=None):
        if dual_rgb and frame is not None:
            saved = frames.get(index(frame))
            if saved is not None:
                frame = by_step[saved.state.step]["wrist"].id
        result = tuple(t for t in transitions
                       if (frame is None or frame in (t.before, t.after))
                       and (action is None or t.action == action)
                       and (since is None or since <= t.time_s) and (until is None or t.time_s <= until))
        note("search", count=len(result))
        return result

    def reach_status(s, target, tol):
        check = preflight(s, target, tol)
        if check not in ("verified", "unreachable", "ik_unverified"):
            raise RuntimeError("invalid reachability check")
        return check

    def transport_route(s, before, target, command, via, relative):
        """Allow only the initial vertical lift before there is a motion baseline."""
        if command != held:
            raise PlanRejected("use a stationary gripper command")
        if held == -1:
            if not .07 <= s.gripper_opening <= .082:
                raise PlanRejected("open gripper unconfirmed")
            return "open"
        if via:
            raise PlanRejected("use a single carrying target")
        last = next((t for t in reversed(transitions) if t.steps), None)
        if not (last and last.ok and last.holding and last.after == before.id):
            raise PlanRejected("unverified grasp or interrupted carry")
        if last.action == "gripper":
            if not _vertical_lift(s, target, relative):
                raise PlanRejected("first lift must be vertical, delta=[0,0,0.06..0.20]")
            return "lift"
        return "carry"

    def execute(action, request, relative=False, speed=1., grip=None, via=(), *, dry_run=False):
        nonlocal held, fault, paused_cell, history
        if paused_cell is not None and paused_cell == toolkit._cell_index:
            raise RuntimeError("motion paused, review feedback before the next Cell")
        if fault:
            raise RuntimeError("feedback unavailable or gripper uncertain, motion disabled")
        s = state()
        if s.terminated or s.truncated:
            raise RuntimeError("episode already ended")
        if transport and action == "gripper" and request[0] == held == 1:
            raise ValueError("already closed, do not reset the lift by reclosing")
        target = request
        full = action == "move" and len(request) == 6
        if full and relative:
            target = so3.relative(s, request)
        elif relative:
            origin = (*s.eef_pos, s.eef_pitch, s.eef_yaw)
            target = _vector((x + y for x, y in zip(origin, request)), (3, 5))
        tol = tolerance
        if adaptive and relative:
            tol = min(tolerance, max(.002, .2 * dist(s.eef_pos, target[:3])))
        if dry_run:
            check = reach_status(s, target, tol)
            note("dry_run", step=s.step, target=target, tolerance_m=tol, status=check)
            return ReachCheck(check, target)

        before = capture(s)
        command = (held if grip is None else grip) if action == "move" else request[0]
        count = control_steps() if control_steps else None
        started = monotonic() - start
        error = backend_status = info = reference = None
        monitored_grip = action == "gripper" and gripper_monitor is not None
        gaps = []
        settled = False if monitored_grip else None
        check = None
        ori_tol = .05
        options = servo_options
        trajectory = action == "move" and getattr(progress, "trajectory", False)
        remaining = None
        if adaptive:
            progress.gaps.clear()
            if action == "move":
                options = dict(tol=tol, step_clip=.02*speed, pitch_step=.08*speed, yaw_step=.08*speed)
                if full:
                    turn = so3.distance(target, s)
                    if turn:
                        # A small corrective twist must not pass the 0.05 rad gate at tick zero.
                        ori_tol = min(.05, max(.005, .2*turn))
                        options["ori_tol"] = ori_tol
                if trajectory and control_budget is not None:
                    if count is None:
                        raise RuntimeError("missing trajectory control step counter")
                    remaining = max(0, control_budget - count)
                    options["max_steps"] = min(150, remaining)
                check = reach_status(s, target, tol)
                if via:
                    previous = s.eef_pos
                    for point in (*via, target):
                        if dist(previous[:2], point[:2]) > .30:
                            raise ValueError("flight leg exceeds planar limit")
                        previous = point
                        if check == "verified":
                            check = reach_status(s, point, tol)
                if via and check == "verified" and remaining != 0:
                    # Only a local, pre-dispatch rejection is recoverable. A driver
                    # exception can mean lost feedback, even if its counter is zero.
                    try:
                        check_flight(s, target, via, options)
                    except FlightRejected as exc:
                        check = "rejected"
                        error = f"{exc}. No motion sent. Replan in the next Cell."
        try:
            use_planner = planner is not None and action == "move" and check == "verified" and remaining != 0
            if transport and use_planner:
                try:
                    route = transport_route(s, before, target, command, via, relative)
                    note("transport_route", step=s.step, route=route, transition=len(transitions))
                    use_planner = route == "carry"
                except PlanRejected as exc:
                    check, use_planner = "rejected", False
                    error = f"{exc}. No motion sent. Review in the next Cell."
            if use_planner:
                try:
                    if via or command != held:
                        raise PlanRejected("explicit waypoints or moving gripper unsupported")
                    carrying = command == 1
                    if carrying:
                        previous = next((t for t in reversed(transitions) if t.steps), None)
                        if not ((cup_mode or object_mode) and previous and previous.ok and previous.holding
                                and previous.after == before.id):
                            raise PlanRejected("unverified payload or closed gripper")
                    fixed = capture(s, "agentview")
                    views = [(camera_reader("agentview", s.step), fixed.depth)]
                    kwargs = {"carrying": True} if carrying else {}
                    if carrying and object_mode:
                        # A new close or release invalidates the old anchor. Reuse
                        # the measured closing frame, never a later predicted pose.
                        close = next((t for t in reversed(transitions) if t.action == "gripper"), None)
                        if not (close and close.ok and close.gripper_command == 1 and close.holding):
                            raise PlanRejected("missing confirmed closing frame")
                        initial = frames[close.after].state
                        anchor = capture(initial, "agentview")
                        initial_views = [(camera_reader("agentview", initial.step), anchor.depth)]
                        if wrist_mode:
                            try:
                                for frame, pair in ((frames[close.after], initial_views), (before, views)):
                                    pair.append((camera_reader("wrist", frame.state.step), frame.depth))
                            except (KeyError, ValueError) as exc:
                                raise PlanRejected("missing wrist calibration") from exc
                        kwargs["grasp"] = initial, initial_views
                        if transport:
                            kwargs["history"] = history
                    reference = planner.plan(s, target, speed, options.get("max_steps", 150), views, **kwargs)
                    if reference is None:
                        raise PlanRejected("missing trajectory")
                    if carrying:
                        if reference.grasp_gap != s.gripper_opening or reference.spheres is None:
                            raise PlanRejected("missing attachment")
                        if object_mode:
                            note("payload_envelope", step=s.step, anchor=anchor.id,
                                 samples=reference.sample_count, support=reference.support,
                                 wrist_samples=reference.wrist_count,
                                 history_samples=len(history) if history is not None else 0,
                                 spheres=reference.spheres.tolist())
                        else:
                            note("cup_envelope", step=s.step, spheres=reference.spheres.tolist())
                    if getattr(reference, "osc_correction", None) is not None:
                        note("osc_retraction", step=s.step, ticks=reference.steps)
                    if getattr(reference, "replan", None) is not None:
                        note("motion_plan", step=s.step, ticks=reference.steps, frame=fixed.id,
                             planned_legs=reference.leg_count, ticks_scope="first_leg")
                    else:
                        note("motion_plan", step=s.step, ticks=reference.steps, frame=fixed.id)
                except PlanRejected as exc:
                    check = "rejected"
                    error = f"{exc}. No motion sent. Review in the next Cell."
                if state() != s or control_steps() != count:
                    raise RuntimeError("state changed during planning")
            if trajectory and remaining == 0:
                backend_status = "no_steps"
            elif check in ("unreachable", "ik_unverified", "rejected"):
                backend_status = check
            elif action == "move":
                pitch, yaw = target[3:] if len(target) == 5 else (None, None)
                if full:
                    progress.hand_angles = target[3:]
                if reference is not None:
                    progress.reference = reference
                if via:
                    progress.via = via
                try:
                    # Zero keeps a partial setpoint while the arm is moving.
                    result = robot.move_pose(xyz=list(target[:3]), target_pitch=pitch, target_yaw=yaw,
                                             gripper=0 if -1 < command < 1 else command, **options)
                finally:
                    if reference is not None:
                        progress.reference = None
                    if full:
                        progress.hand_angles = None
                    if via:
                        progress.via = ()
                backend_status = getattr(result, "status", None)
                if progress is not None:
                    info = progress.consume()
                    backend_status = backend_status or info["status"]
                    if backend_status == "stalled":
                        paused_cell = toolkit._cell_index
                    note("progress", transition=len(transitions), **info)
            elif monitored_grip:
                if count is None:
                    raise RuntimeError("missing gripper step counter")
                remaining = None if control_budget is None else control_budget - count
                result, gaps = gripper_monitor.drive(robot, command, remaining)
                backend_status = getattr(result, "status", None)
                pulses = dict(pulses=list(gripper_monitor.pulses)) if getattr(gripper_monitor,'aperture_control',False) else {}
                note("gripper_progress", transition=len(transitions), gaps_m=gaps, **pulses)
            else:
                result = robot.set_gripper(gripper=command)
                backend_status = getattr(result, "status", None)
            if backend_status == "timeout" or (backend_status == "blocked" and action == "gripper"):
                fault = True
        except BaseException as exc:
            # H2's EpisodeFinished is a BaseException. Preserve its stop semantics.
            error = type(exc).__name__
            if action == "gripper" or not isinstance(exc, ValueError):
                fault = True
            raise
        finally:
            end = after = steps = None
            try:
                end = state()
                if check == "rejected" and end != s:
                    raise RuntimeError("state changed during trajectory validation")
                if count is not None:
                    steps = int(control_steps() - count)
                    if error and steps:
                        fault = True
                    if steps < 0 or (steps > 0 and end.step <= s.step):
                        end = None
                        raise RuntimeError("stale state after physical motion")
                    if monitored_grip and not error and (len(gaps) != steps or
                            (steps and abs(gaps[-1] - end.gripper_opening) > 1e-5)):
                        raise RuntimeError("gripper readings disagree with recorded motion")
                after = capture(end).id
            except Exception as exc:
                fault = True
                error = error or type(exc).__name__
            delta = rotation = opening = reached = residual = angular_error = None
            if end is not None:
                delta = tuple(b - a for a, b in zip(s.eef_pos, end.eef_pos))
                rotation = _rotation(s.eef_quat, end.eef_quat)
                opening = end.gripper_opening - s.gripper_opening
                if action == "move":
                    residual = dist(end.eef_pos, target[:3])
                    if full:
                        angular_error = so3.distance(target, end)
                        reached = residual <= tol and angular_error <= ori_tol
                    else:
                        angles = zip(target[3:], (end.eef_pitch, end.eef_yaw))
                        reached = residual <= tol and all(abs(atan2(sin(a-b), cos(a-b))) <= 0.05
                                                         for a, b in angles)
            if check == "rejected" and not fault:
                status, reached = "rejected", False
            elif error:
                status = "timeout" if error == "TimeoutError" else "error"
            elif backend_status == "no_steps":
                status = "no_steps"
            elif backend_status in ("unreachable", "ik_unverified"):
                status, reached = backend_status, False
            elif backend_status in ("blocked", "timeout", "stalled", "waypoint_missed", "grip_changed"):
                status = backend_status
            elif end.truncated:
                status = "truncated"
            elif monitored_grip and end.terminated:
                status = "terminated"
            elif action == "gripper":
                status = "no_steps" if steps == 0 else "commanded"
                if steps != 0:
                    held = command
                    if monitored_grip:
                        check_gap = getattr(gripper_monitor, "settled", None)
                        settled = check_gap(command, gaps) if check_gap else gripper_settled(gaps)
                        if not settled:
                            status = "settle_timeout"
                            paused_cell = toolkit._cell_index
            elif reached:
                status = "reached"
            elif steps is not None and steps >= 150:
                status = "step_limit"
            else:
                status = "not_reached"
            fields = (len(transitions), started, before.id, after, action, relative, request, target, command,
                      delta, rotation, opening, steps, status, reached, residual,
                      end and end.terminated, end and end.truncated, error)
            if adaptive or monitored_grip:
                if grip is not None and steps and not error:
                    held = command
                holding = None
                if -1 < command < 1:
                    holding = None
                elif settled:
                    holding = estimate_holding(command, gaps[-GAP_WINDOW:])
                elif not monitored_grip and not error and steps and backend_status not in ("blocked", "timeout"):
                    holding = estimate_holding(command, progress.gaps)
                left = None if control_budget is None or steps is None else max(0, control_budget-count-steps)
                t = MotionTransition(*fields, tol if action == "move" else None,
                                     speed if action == "move" else None, check,
                                     status in ("blocked", "stalled"), holding, left, settled,
                                     end.gripper_opening if end is not None else None,
                                     orientation_error_rad=angular_error,
                                     orientation_tolerance_rad=ori_tol if full else None)
            else:
                t = Transition(*fields)
            if diagnose is not None and isinstance(t, MotionTransition):
                diagnostic = None
                if action == "move" and after is not None and not error:
                    diagnostic = diagnose(t, frames, transitions, info)
                t = DiagnosedMotion(**asdict(t), diagnostic=diagnostic)
            if transport and info and info.get("turn_stop"):
                t = replace(t, error=f"Turn interrupted after {steps} steps: {info['turn_stop']}.")
            if transport and info and info.get("joint_stop") and t.status == "stalled":
                stop = info["joint_stop"]
                t = replace(t, error=(f"Joint {stop['joint_1based']} tracking deviation "
                                      f"{stop['deviation_rad']:+.4f} rad at tick {stop['tick']} "
                                      f"exceeded {stop['limit_rad']:.2f} rad. Carry interrupted."))
            if transport and steps:
                if action == "gripper":
                    history = None
                elif reference is not None and t.ok and t.holding:
                    history = reference.samples
            transitions.append(t)
            if segment_cells and not t.ok:
                paused_cell = toolkit._cell_index
            note("transition", **asdict(t))
            if on_transition is not None:
                on_transition(transitions, frames)
        if fault:
            raise RuntimeError("unconfirmed action, motion disabled. Inspect memory.read()")
        return t

    def move(pose=None, *, delta=None):
        if (pose is None) == (delta is None):
            raise ValueError("provide exactly one of pose or delta")
        return execute("move", _vector(pose if delta is None else delta, (3, 5)), delta is not None)

    def adaptive_move(pose=None, *, delta=None, speed=1., grip=None, via=(), phases=None, dry_run=False):
        nonlocal paused_cell
        if type(dry_run) is not bool:
            raise TypeError("dry_run must be a boolean")
        if dry_run and (not dry_run_moves or phases is not None or len(via) or grip is not None):
            raise ValueError("dry_run needs endpoint checks enabled and a single pose or delta without grip")
        if phases is not None:
            if (not segment_cells or pose is not None or delta is not None or grip is not None or
                    len(via) or speed != 1. or not isinstance(phases, (tuple, list))
                    or not 1 <= len(phases) <= LIMIT):
                raise ValueError("use phases alone with 1..8 commands in a segmented Cell")
            version = queue.start(carrying=bool(transitions and transitions[-1].holding))
            issued = []
            try:
                for i, row in enumerate(phases):
                    queue.offer(version, i, row)
                for _ in phases:
                    result = queue.step(version)
                    if result is None:
                        raise ValueError(queue.reason or "unavailable phase")
                    issued.append(result.id)
                    if queue.reason:
                        break
                return result
            finally:
                if queue.reason:
                    paused_cell = toolkit._cell_index
                note("phase_plan", plan=version, requested=len(phases), executed=len(issued),
                     stopped=queue.reason, ids=issued)
                queue.cancel(version, "completed")
        if (pose is None) == (delta is None):
            raise ValueError("provide exactly one of pose or delta")
        if (not isinstance(speed, (int, float, np.integer, np.floating)) or isinstance(speed, bool)
                or not .1 <= speed <= 1.):
            raise ValueError("speed must be a ratio in [0.1, 1]")
        target = _vector(pose if delta is None else delta, (3, 5, 6))
        if len(target) == 6 and not getattr(progress, "trajectory", False):
            raise ValueError("full orientation requires trajectory motion")
        if len(via) >= LIMIT or (len(via) and (delta is not None or grip is not None
                                        or not getattr(progress, "trajectory", False))):
            raise ValueError("via requires an absolute trajectory, unchanged gripper and 1-7 waypoints")
        points = tuple(_vector(p, (len(target),)) for p in via)
        return execute("move", target, delta is not None, float(speed),
                       None if grip is None else _grip(grip), points, dry_run=dry_run)

    def gripper(command):
        return execute("gripper", (_grip(command),))

    def aperture(fraction):
        if (type(fraction) not in (float, int) or not 0 <= fraction <= 1):
            raise ValueError("Use a finite gripper opening from 0 to 1")
        return execute("gripper", (1 - round(10 * fraction) / 5,))

    def preview_path(points, speed, *, relative=False):
        """Check the same reach witnesses and trajectory limits as adaptive_move."""
        current = state()
        previous = current.eef_pos
        tol = min(tolerance,max(.002,.2*dist(previous,points[-1][:3]))) if relative else tolerance
        for i, point in enumerate(points):
            if dist(previous[:2],point[:2]) > .30:
                return dict(ok=False, status='split_planar_move', waypoint=i)
            status = reach_status(current, point, tol)
            if status != 'verified':
                return dict(ok=False, status=status, waypoint=i)
            previous = point
        options = dict(step_clip=.02*speed, pitch_step=.08*speed, yaw_step=.08*speed,
                       tol=tol, max_steps=150)
        try:
            steps = check_flight(current,points[-1],points[:-1],options)
        except FlightRejected as exc:
            return dict(ok=False, status='rejected', detail=str(exc))
        left = min(150,control_budget-control_steps()) if control_budget is not None else 150
        return dict(ok=steps<=left, status='verified' if steps<=left else 'over_budget',
                    planned_steps=steps)

    if getattr(gripper_monitor,'aperture_control',False) and not transport:
        toolkit._set_aperture = aperture
        if adaptive and getattr(progress, "trajectory", False):
            toolkit._contact_preview = preview_path

    queue = PhaseQueue(state, adaptive_move, gripper)
    memory = SimpleNamespace(read=read, search=search, model_state={})
    toolkit._globals.update(robo=SimpleNamespace(observe=observe, state=state,
                                                 move=adaptive_move if adaptive else move, gripper=gripper),
                            look=look, memory=memory)
    if camera_reader is not None and depth_reader is not None:
        toolkit._globals["robo"].pixel_to_3d = pixel_to_3d
        toolkit._compartments = layout
        toolkit._panel = panel_geometry
        toolkit._measure = measure
        if region_measure:
            toolkit._globals["robo"].measure = measure
        if enable_heightmap:
            toolkit._globals["robo"].heightmap = heightmap
    toolkit.images, toolkit.feedback = "none", "pure"
    return memory
