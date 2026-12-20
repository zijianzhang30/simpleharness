"""Optional motion planning below the Cell API. All lengths in metres."""
from dataclasses import dataclass

import numpy as np


class PlanRejected(Exception):
    """No command was dispatched. The caller may replan from a fresh observation."""


def cloud(camera, depth, voxel=.01):
    """Unproject the observed surfaces only. Unknown space is not certified free."""
    if depth.shape != (camera.height, camera.width):
        raise PlanRejected("depth resolution mismatch")
    y, x = np.nonzero(np.isfinite(depth) & (depth > 0))
    if len(x) < 3:
        raise PlanRejected("missing scene depth")
    rays = np.column_stack((x, y, np.ones(len(x)))) @ np.linalg.inv(camera.raster_intrinsics).T
    pose = camera.camera_to_world
    points = (rays * depth[y, x, None]) @ pose[:3, :3].T + pose[:3, 3]
    indices = np.unique(np.floor(points / voxel), axis=0, return_index=True)[1]
    return points[indices]


@dataclass(frozen=True)
class JointPlan:
    positions: np.ndarray
    dt: float

    def validate(self, start, goal, lower, upper):
        q = np.asarray(self.positions, dtype=float)
        if (q.ndim != 2 or q.shape[1] != len(start) or not 2 <= len(q) <= 4096
                or not np.isfinite(q).all() or not 0 < self.dt <= .1
                or np.any(q < lower) or np.any(q > upper)
                or np.max(abs(q[0]-start)) > .01 or np.max(abs(q[-1]-goal)) > .01
                or np.max(abs(np.diff(q, axis=0))) > .25):
            raise PlanRejected("invalid joint path")
        return q


def check_payload(points, poses, spheres, margin=.01):
    """Reject a swept tool-relative sphere envelope near observed obstacles.

    poses are world-from-tool matrices. Caller must supply a rigid grasp and
    obstacle cloud excluding the held object. Never infer clearance from no data.
    """
    from scipy.spatial import cKDTree
    points, poses, spheres = [np.asarray(a, dtype=float) for a in (points, poses, spheres)]
    if (points.ndim != 2 or points.shape[1:] != (3,) or not len(points)
            or poses.ndim != 3 or poses.shape[1:] != (4, 4) or len(poses) < 2
            or spheres.ndim != 2 or spheres.shape[1:] != (4,) or not len(spheres)
            or not all(np.isfinite(a).all() for a in (points, poses, spheres))
            or not np.isfinite(margin) or margin < 0 or np.any(spheres[:, 3] <= 0)):
        raise PlanRejected("unverified payload or scene")
    rotations = poses[:, :3, :3]
    if (not np.allclose(rotations.swapaxes(1, 2) @ rotations, np.eye(3), atol=1e-6)
            or not np.allclose(np.linalg.det(rotations), 1)
            or not np.allclose(poses[:, 3], [0, 0, 0, 1])):
        raise PlanRejected("invalid tool transform")
    tree = cKDTree(points)
    centers = rotations @ spheres[:, :3].T + poses[:, :3, 3:4]
    # Bound intermediate distances assuming linear TCP travel and shortest-arc rotation.
    angle = np.arccos(np.clip(((rotations[1:] * rotations[:-1]).sum((1, 2))-1)/2, -1, 1))
    travel = np.linalg.norm(np.diff(poses[:, :3, 3], axis=0), axis=1)
    bound = travel[:, None] + angle[:, None]*np.linalg.norm(spheres[:, :3], axis=1)
    distances, indices = tree.query(centers.swapaxes(1, 2))
    # A blocked start applies to every goal from this same observation.
    # Use the endpoint distance itself, not the motion-dependent sweep bound.
    start = distances[0] - spheres[:, 3]
    if start.min() <= margin:
        sphere = start.argmin()
        obstacle = points[indices[0, sphere]].round(3).tolist()
        raise PlanRejected(f"payload clearance at start near world XYZ {obstacle} m "
                           f"is {1000*start[sphere]:.1f} mm, requires >{1000*margin:g} mm. "
                           "Changing the goal alone cannot clear the start")
    if np.any(np.minimum(distances[:-1], distances[1:]) <= spheres[:, 3] + margin + bound/2):
        slack = np.minimum(distances[:-1], distances[1:]) - spheres[:, 3] - bound/2
        leg, sphere = np.unravel_index(slack.argmin(), slack.shape)
        i = leg + int(distances[leg+1, sphere] < distances[leg, sphere])
        obstacle = points[indices[i, sphere]].round(3).tolist()
        raise PlanRejected(f"payload clearance unverified near world XYZ {obstacle} m "
                           f"at sample {i}/{len(poses)-1}, lower bound {1000*slack[leg,sphere]:.1f} mm "
                           f"requires >{1000*margin:g} mm")


class AspireCuRobo:
    """In-process adapter to the pinned ASPIRE cuRobo V2 planning service."""

    def plan(self, start, goal, obstacles, hand_spheres=None):
        from cap_harness.providers.curobo import service
        if service._collision_disabled("panda") or not len(obstacles):
            raise PlanRejected("collision scene unavailable")
        request = service.PlanRequest(
            base_frame="robot_base", model="panda", arm="primary",
            joint_positions={"primary": start.tolist()},
            joint_names={"primary": [f"robot0_joint{i}" for i in range(1, 8)]},
            base_transforms={"primary": np.eye(4).tolist()},
            end_effector_links={"primary": "panda_hand"},
            scene_points_base64=service.encode_numpy(obstacles.astype(np.float32)),
            target=service.Target(type="joints", joint_positions=goal.tolist()))
        try:
            if hand_spheres is not None:
                return self._carry(service, request, hand_spheres)
            response = service._plan(request)
        except service.HTTPException as exc:
            raise PlanRejected(f"cuRobo refused path ({exc.status_code}): {str(exc.detail)[:180]}") from exc
        return JointPlan(service.decode_numpy(response.joint_positions_base64), response.dt_s)

    @staticmethod
    def _carry(service, request, hand_spheres):
        """Single-threaded worker. Build the scene before changing the cached robot."""
        spheres = np.asarray(hand_spheres, dtype=float)
        if (spheres.ndim != 2 or spheres.shape[1:] != (4,) or not len(spheres)
                or not np.isfinite(spheres).all() or np.any(spheres[:, 3] <= 0)
                or service._robot_config(request) != "franka.yml"):
            raise PlanRejected("invalid Panda attachment")
        service._validate(request)
        planner = service._planner(request)
        current = service._state(request, planner)
        goal = service._joint_goal(request, planner)
        manager = planner.trajopt_solver.core.attachment_manager
        params = manager.kinematics_params
        if len(spheres) > len(params.get_link_spheres("attached_object")):
            raise PlanRejected("insufficient attachment sphere slots")
        try:
            manager.update(params.link_spheres.new_tensor(spheres), current)
            feasible = service._configuration_feasibility(planner, current, goal)
            if feasible is None or len(feasible) != 2:
                raise PlanRejected("attached start and goal feasibility unavailable")
            start_ok, goal_ok = feasible
            if not start_ok:
                blocked = "start" if goal_ok else "start and goal"
                raise PlanRejected(f"attached {blocked} infeasible. Changing the goal alone cannot clear the start")
            if not goal_ok:
                raise PlanRejected("attached goal infeasible. Start verified, choose a different target")
            result = planner.plan_cspace(goal, current)
            q, dt, names = service._trajectory(result, planner=planner, current=current, goal_state=goal)
            indices = service._requested_indices(request, request.arm, names)
            return JointPlan(q[:, indices], dt)
        finally:
            manager.detach("attached_object")


class IsolatedCuRobo:
    """Keep GPU dependencies outside the simulator Python. One worker per episode."""

    def __init__(self, python, timeout=120, device=None):
        import os
        import atexit
        import socket
        import subprocess
        from pathlib import Path
        parent, child = socket.socketpair()
        parent.settimeout(timeout)
        self.sock = parent
        env = os.environ.copy()
        if device is not None:
            env.setdefault("CUDA_VISIBLE_DEVICES", str(device))
        with child:
            self.process = subprocess.Popen(
                [str(python), "-I", "-B", str(Path(__file__).resolve()), str(child.fileno())],
                pass_fds=(child.fileno(),), env=env)
        self.reader = parent.makefile("rb")
        atexit.register(self.close)

    def close(self):
        import subprocess
        self.reader.close()
        self.sock.close()
        try:
            self.process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()

    def plan(self, start, goal, obstacles, hand_spheres=None):
        import json
        try:
            request = [x.tolist() for x in (start, goal, obstacles)]
            if hand_spheres is not None:
                request.append(hand_spheres.tolist())
            self.sock.sendall(json.dumps(request, allow_nan=False).encode()+b"\n")
            line = self.reader.readline(4 << 20)
            if not line.endswith(b"\n"):
                raise RuntimeError("incomplete cuRobo response")
            response = json.loads(line)
            if "error" in response:
                raise PlanRejected(response["error"])
            return JointPlan(np.asarray(response["q"], dtype=float), float(response["dt"]))
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
            self.close()
            raise PlanRejected("cuRobo worker unavailable") from exc


if __name__ == "__main__":
    import json
    import socket
    import sys
    solver = AspireCuRobo()
    with socket.socket(fileno=int(sys.argv[1])) as channel, channel.makefile("rb") as stream:
        for line in stream:
            try:
                plan = solver.plan(*(np.asarray(x, dtype=float) for x in json.loads(line)))
                response = dict(q=plan.positions.tolist(), dt=plan.dt)
            except PlanRejected as exc:
                response = dict(error=str(exc))
            channel.sendall(json.dumps(response, allow_nan=False).encode()+b"\n")
