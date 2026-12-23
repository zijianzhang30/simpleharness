"""Rigid eye-in-hand calibration from paired RGB-D views on an H2 host.

The hand frame uses the logged grasp-point position and the hand orientation.
Only the offline feature extractor needs OpenCV. Distances are in metres.
"""

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from .geometry import Camera
from simpleharness.adapters.libero.panda import _rotation


def hand_pose(position, quaternion):
    p, q = np.asarray(position, float), np.asarray(quaternion, float)
    if (p.shape != (3,) or q.shape != (4,) or not np.isfinite(p).all()
            or not np.isclose(np.linalg.norm(q), 1, atol=.01)):
        raise ValueError("invalid measured grip position or xyzw hand quaternion")
    h = np.eye(4)
    h[:3, :3], h[:3, 3] = _rotation(q), p
    return h


@dataclass(frozen=True)
class WristMount:
    """The camera pose here is relative to the hand, never the world."""
    relative: Camera

    def at(self, position, quaternion):
        c = self.relative
        pose = hand_pose(position, quaternion) @ c.camera_to_world
        return Camera(c.intrinsics, pose, c.width, c.height)

    def save(self, path, rig):
        if not isinstance(rig, str) or not rig.strip():
            raise ValueError("specify the camera/arm rig")
        c = self.relative
        obj = dict(schema="h2-wrist-1", rig=rig, width=c.width, height=c.height,
                   K=c.intrinsics.tolist(), camera_to_hand=c.camera_to_world.tolist())
        Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")

    @classmethod
    def load(cls, path, rig):
        obj = json.loads(Path(path).read_bytes())
        if (obj.get("schema") != "h2-wrist-1" or not isinstance(rig, str)
                or not rig.strip() or rig != obj.get("rig")):
            raise ValueError("wrong wrist rig or calibration version")
        return cls(Camera(obj["K"], obj["camera_to_hand"], obj["width"], obj["height"]))


def _features(rgb):
    import cv2

    if rgb.ndim != 3 or rgb.shape[-1] != 3 or rgb.dtype != np.uint8:
        raise ValueError("expected uint8 RGB")
    detector = cv2.SIFT_create(nfeatures=1100, contrastThreshold=.012, edgeThreshold=14)
    points, descriptors = detector.detectAndCompute(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), None)
    if len(points) < 2:
        return None, None
    # RootSIFT descriptor.
    desc = np.sqrt(descriptors / np.maximum(descriptors.sum(1, keepdims=True), 1e-6))
    return np.array([p.pt for p in points]), desc


def _surface(camera, depth, uv):
    col, row = np.rint(uv).astype(int)
    if not (2 <= col < camera.width-2 and 2 <= row < camera.height-2):
        return None
    patch = depth[row-2:row+3, col-2:col+3]
    if (not np.isfinite(patch).all() or np.min(patch) <= 0
            or np.ptp(np.percentile(patch, (10, 90))) > .05):
        return None
    return np.asarray(camera.back_project(uv[::-1], depth[row, col]))


def match_pair(global_camera, wrist_intrinsics, global_frame, wrist_frame):
    """Return rows [camera XYZ, world XYZ, global u,v, wrist u,v] from one instant.

    Frames must be supplied as synchronized RGB/optical-depth pairs. Wrist
    extrinsics are deliberately absent. The caller owns hardware sync.
    """
    import cv2

    g, z = global_frame
    w, d = wrist_frame
    if (g.shape[:2] != (global_camera.height, global_camera.width)
            or g.shape[:2] != z.shape or w.shape[:2] != d.shape):
        raise ValueError("misaligned or differently sized depth/RGB")
    local = Camera(wrist_intrinsics, np.eye(4), w.shape[1], w.shape[0])
    a, da = _features(g)
    b, db = _features(w)
    empty = np.empty((0, 10))
    if da is None or db is None:
        return empty
    bf = cv2.BFMatcher(cv2.NORM_L2)
    forward = bf.knnMatch(da, db, k=2)
    reverse = bf.knnMatch(db, da, k=2)
    seen, rows = set(), []
    for i, (m, n) in enumerate(forward):
        j = m.trainIdx
        x, y = reverse[j]
        if x.trainIdx != i or m.distance >= .80*n.distance or x.distance >= .86*y.distance:
            continue
        key = tuple(np.rint([*a[i], *b[j]]).astype(int))
        if key in seen:
            continue
        seen.add(key)
        world = _surface(global_camera, z, a[i])
        wrist = _surface(local, d, b[j])
        if world is None or wrist is None or not .09 < wrist[2] < 1.25:
            continue
        rows.append([*wrist, *world, *a[i], *b[j]])
    return np.asarray(rows, float).reshape(-1, 10)


def correspondences(matches, position, quaternion):
    """Express the global measurement in the measured hand frame."""
    h = hand_pose(position, quaternion)
    result = np.asarray(matches, float).copy()
    result[:, 3:6] = (result[:, 3:6] - h[:3, 3]) @ h[:3, :3]
    return result


def _rigid(x, y, weights):
    weights = weights / weights.sum()
    a, b = weights @ x, weights @ y
    u, _, vt = np.linalg.svd((x-a).T @ (weights[:, None]*(y-b)))
    rotation = vt.T @ np.diag([1, 1, np.sign(np.linalg.det(vt.T @ u.T))]) @ u.T
    return rotation, b - rotation @ a


def _distances(x):
    sq = np.sum(x*x, axis=1)
    return np.sqrt(np.maximum(0, sq[:, None]+sq[None, :]-2*(x @ x.T)))


def _spread(x):
    return np.linalg.svd(x-x.mean(0), compute_uv=False)[1] / np.sqrt(len(x))


def fit_mount(points, frames, wrist_intrinsics, width, height):
    """Consensus over multiple poses. Reject weak support instead of emitting a pose."""
    a, frames = np.asarray(points, float), np.asarray(frames)
    if (a.ndim != 2 or a.shape[1] != 6 or not np.isfinite(a).all()
            or frames.shape != (len(a),) or not np.issubdtype(frames.dtype, np.integer)):
        raise ValueError("need N paired 3D points and N integer pose IDs")
    # Repeated stills should not dominate. Bound pairwise memory for long logs.
    indices = np.unique(np.rint(a/.004), axis=0, return_index=True)[1]
    rng = np.random.default_rng(42)
    if len(indices) > 1500:
        indices = rng.choice(indices, 1500, replace=False)
    x, y = a[indices, :3], a[indices, 3:]
    if len(x) < 12 or len(np.unique(frames[indices])) < 6:
        raise ValueError("too few distinct points or hand poses")
    # A rigid transform preserves distances. Generate non-collinear, compatible triples.
    limit = .018
    dx, dy = _distances(x), _distances(y)
    edges = (np.abs(dx-dy) < limit) & (dx > .05) & (dy > .05)
    pairs = np.argwhere(np.triu(edges, 1))
    score, best = 0., None
    for i, j in pairs[rng.permutation(len(pairs))[:3500]]:
        candidates = np.flatnonzero(edges[i] & edges[j])
        if not len(candidates):
            continue
        k = rng.choice(candidates)
        sample = [i, j, k]
        if np.linalg.norm(np.cross(x[i]-x[j], x[k]-x[j])) < .003:
            continue
        r, t = _rigid(x[sample], y[sample], np.ones(3))
        err = np.linalg.norm(x @ r.T+t-y, axis=1)
        quality = np.maximum(0, 1-(err/limit)**2).sum()
        if quality > score:
            best, score = (r, t), quality
    if best is None:
        raise ValueError("no non-collinear consensus")
    r, t = best
    for _ in range(15):
        err = np.linalg.norm(x @ r.T+t-y, axis=1)
        weights = np.maximum(0, 1-(err/limit)**2)
        if np.count_nonzero(weights) < 12:
            raise ValueError("too few consistent point pairs")
        r, t = _rigid(x, y, weights)
    err = np.linalg.norm(x @ r.T+t-y, axis=1)
    ii = err < limit
    support = indices[ii]
    poses = len(np.unique(frames[support]))
    if (len(support) < 12 or poses < 6 or np.median(err[ii]) > .008
            or _spread(x[ii]) < .02 or _spread(y[ii]) < .02):
        raise ValueError("weak cross-pose support or poor geometric spread")
    tr = np.eye(4)
    tr[:3, :3], tr[:3, 3] = r, t
    return WristMount(Camera(wrist_intrinsics, tr, width, height)), support


@dataclass(frozen=True)
class WristFit:
    mount: WristMount
    points: np.ndarray
    pose_ids: np.ndarray
    frame_ids: np.ndarray
    support: np.ndarray


def calibrate_wrist(global_camera, wrist_intrinsics, observations):
    """Offline fit for one fixed global rig and one wrist installation.

    Yield (frame_id, measured_position, xyzw, global_rgbd, wrist_rgbd) per
    synchronized exposure. A frame ID is a unique string. Each RGB-D input
    is (uint8 RGB, aligned optical depth in metres). Groups nearly stationary
    measurements to check support across multiple hand poses.
    """
    points, poses, labels = [], [], []
    pose_groups, seen = {}, set()
    shape = None
    for name, position, quaternion, global_frame, wrist_frame in observations:
        if not isinstance(name, str) or not name or name in seen:
            raise ValueError("expected unique string frame IDs")
        seen.add(name)
        if shape is None:
            shape = wrist_frame[0].shape[:2]
        if wrist_frame[0].shape[:2] != shape:
            raise ValueError("changed wrist resolution")
        h = hand_pose(position, quaternion)
        tag = tuple(np.r_[np.rint(h[:3, 3]/.005), np.rint(h[:3, :3].ravel()/.03)].astype(int))
        group = pose_groups.setdefault(tag, len(pose_groups))
        pairs = match_pair(global_camera, wrist_intrinsics, global_frame, wrist_frame)
        points.extend(correspondences(pairs, position, quaternion))
        poses.extend([group] * len(pairs))
        labels.extend([name] * len(pairs))
    if not points:
        raise ValueError("no usable paired observations")
    a, ids = np.asarray(points), np.asarray(poses)
    mount, indices = fit_mount(a[:, :6], ids, wrist_intrinsics, shape[1], shape[0])
    return WristFit(mount, a, ids, np.asarray(labels), indices)
