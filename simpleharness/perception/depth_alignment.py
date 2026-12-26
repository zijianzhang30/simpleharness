"""Offline refinement of a wrist mount and one or more fixed RGB-D cameras.

Inputs are synchronized metric depth pairs and measured hand poses, all in
the same robot frame. Start from calibrated pinhole cameras. This local
point-to-plane fit cannot resolve an unknown lens model or a clock offset.
"""
from collections import Counter
from dataclasses import dataclass, replace
from typing import Iterable, Mapping

import numpy as np

from simpleharness.manipulation import so3
from .geometry import Camera
from .wrist_calibration import WristMount, hand_pose


@dataclass(frozen=True)
class DepthPair:
    exposure: str
    rig: str
    position: tuple
    quaternion_xyzw: tuple
    fixed_depth: np.ndarray
    wrist_depth: np.ndarray


@dataclass(frozen=True)
class Alignment:
    fixed: dict[str, Camera]
    wrist: WristMount
    support: dict[str, int]
    checks: dict[str, dict]


def _cloud(camera, depth):
    depth = np.asarray(depth, dtype=float)
    if depth.shape != (camera.height, camera.width):
        raise ValueError('Optical depth shape differs from calibration')
    y, x = np.indices(depth.shape)
    rays = np.stack((x, y, np.ones_like(x)), -1) @ np.linalg.inv(camera.raster_intrinsics).T
    return rays * np.where(np.isfinite(depth) & (depth > 0), depth, 0)[..., None]


@dataclass
class _Frame:
    rig: str
    hand: np.ndarray
    points: np.ndarray
    cloud: np.ndarray
    normals: np.ndarray


def _prepare(pair, fixed, wrist):
    hand = hand_pose(pair.position, pair.quaternion_xyzw)
    cloud = _cloud(fixed[pair.rig], pair.fixed_depth)
    dy, dx = np.gradient(cloud, axis=(0, 1))
    normals = np.cross(dx, dy)
    normals /= np.maximum(np.linalg.norm(normals, axis=-1, keepdims=True), 1e-10)
    # Reject missing values, depth edges and grazing views before association.
    valid = ((np.linalg.norm(dx, axis=-1) < .012) & (np.linalg.norm(dy, axis=-1) < .012)
             & (cloud[..., 2] > 0))
    normals[~valid] = 0
    step = max(1, min(wrist.height, wrist.width)//64)
    pts = _cloud(wrist, pair.wrist_depth)[1::step, 1::step].reshape(-1, 3)
    pts = pts[(pts[:, 2] > .14) & (pts[:, 2] < 1.5)]
    return _Frame(pair.rig, hand, pts, cloud.astype('f'), normals.astype('f'))


def _matches(frame, fixed, wrist):
    """Associate visible wrist points with nearby fixed-camera tangent planes."""
    a, b, h = wrist.camera_to_world, fixed.camera_to_world, frame.hand
    arm_offset = frame.points @ a[:3, :3].T
    world = (arm_offset + a[:3, 3]) @ h[:3, :3].T + h[:3, 3]
    local = (world - b[:3, 3]) @ b[:3, :3]
    uvz = local @ fixed.raster_intrinsics.T
    uv = uvz[:, :2] / np.maximum(uvz[:, 2, None], 1e-5)
    visible = ((local[:, 2] > .14) & (uv >= 1).all(axis=1)
               & (uv < [fixed.width-2, fixed.height-2]).all(axis=1))
    u, v = np.rint(uv[visible]).astype(int).T
    normals = frame.normals[v, u] @ b[:3, :3].T
    offsets = frame.cloud[v, u] @ b[:3, :3].T
    error = np.einsum('ij,ij->i', world[visible] - offsets - b[:3, 3], normals)
    supported = ((np.linalg.norm(normals, axis=1) > .9)
                 & (abs(local[visible, 2] - frame.cloud[v, u, 2]) < .04))
    return error[supported], normals[supported], arm_offset[visible][supported], offsets[supported]


def _linearize(frame, fixed, wrist, sigma):
    residual, n, wa, fb = _matches(frame, fixed, wrist)
    use = abs(residual) < 3*sigma
    residual, n = residual[use], n[use]
    # Translations are in the parent frame. Rotations act around camera centres.
    hand_normals = n @ frame.hand[:3, :3]
    jac = np.column_stack((hand_normals, np.cross(wa[use], hand_normals),
                           -n, -np.cross(fb[use], n)))
    weights = 1/(1+(residual/sigma)**2)
    weighted = jac.T * weights
    return weighted @ jac, -(weighted @ residual), len(residual)


def _update(camera, change, original):
    pose = camera.camera_to_world.copy()
    pose[:3, 3] += change[:3]
    pose[:3, :3] = so3.exp(change[3:]) @ pose[:3, :3]
    anchor = original.camera_to_world
    if (np.linalg.norm(pose[:3, 3] - anchor[:3, 3]) > .03
            or np.linalg.norm(so3.log(pose[:3, :3] @ anchor[:3, :3].T)) > .06):
        raise ValueError('Refinement left the local calibration neighbourhood')
    return replace(camera, camera_to_world=pose)


def _check(frames, fixed, wrist, candidate, new_wrist):
    """Require lower clipped residual on independent views without losing support."""
    rows = {k: [] for k in fixed}
    for frame in frames:
        k = frame.rig
        before = _matches(frame, fixed[k], wrist)[0]
        after = _matches(frame, candidate[k], new_wrist)[0]
        if len(before) < 100:
            continue
        if len(after) < .85*len(before):
            raise ValueError(f'{k} lost depth overlap')
        rows[k].append([np.mean(np.minimum(abs(r), .01)) for r in (before, after)])
    result = {}
    for k, pairs in rows.items():
        if len(pairs) < 3:
            raise ValueError(f'{k} needs independent checks with overlap')
        before, after = np.mean(pairs, axis=0)
        if after >= before or after > .005:
            raise ValueError(f'{k} failed the held-out depth check')
        result[k] = dict(frames=len(pairs), before_m=float(before), after_m=float(after))
    return result


def refine_depth(fixed: Mapping[str, Camera], wrist: WristMount,
                 training: Iterable[DepthPair], checks: Iterable[DepthPair]) -> Alignment:
    """Return a new calibration only after geometric and held-out checks.

    Each fixed installation has its own rig name. All rigs share the wrist
    mount. Use separate trajectories for checks, with unique exposure IDs.
    Keep the original calibration if the fit raises ValueError.
    """
    if not fixed:
        raise ValueError('Missing fixed cameras')
    seen = set()

    def prepare(pairs):
        for pair in pairs:
            if not pair.exposure or pair.exposure in seen or pair.rig not in fixed:
                raise ValueError('Repeated exposure or unknown rig')
            seen.add(pair.exposure)
            yield _prepare(pair, fixed, wrist.relative)

    frames = list(prepare(training))
    rigs = sorted(fixed)
    if len(frames) < 6:
        raise ValueError('Too few exposures')
    # A changing hand orientation is necessary to separate the two extrinsics.
    rotations = np.array([so3.log(f.hand[:3, :3] @ frames[0].hand[:3, :3].T) for f in frames])
    if np.linalg.svd(rotations, compute_uv=False)[1] < .1:
        raise ValueError('Insufficient wrist rotation about independent axes')
    original = [wrist.relative] + [fixed[k] for k in rigs]
    cameras = list(original)
    blocks = {k: i+1 for i, k in enumerate(rigs)}
    size = len(cameras)*6
    for sigma in (.008, .006, .004, .003, .002, .0015, .001, .001):
        normal = np.zeros((size, size))
        rhs = np.zeros(size)
        support = Counter()
        for frame in frames:
            i = blocks[frame.rig]
            a, b, count = _linearize(frame, cameras[i], cameras[0], sigma)
            if count < 60:
                continue
            support[frame.rig] += 1
            idx = np.r_[0:6, 6*i:6*i+6]
            normal[np.ix_(idx, idx)] += a
            rhs[idx] += b
        if any(support[k] < 4 for k in rigs) or np.linalg.cond(normal) > 1e7:
            raise ValueError('Insufficient support or degenerate depth geometry')
        change = np.linalg.solve(normal + .8*np.eye(size), rhs).reshape(-1, 6)
        cameras = [_update(c, d, o) for c, d, o in zip(cameras, change, original)]
    candidate = dict(zip(rigs, cameras[1:]))
    report = _check(prepare(checks), fixed, wrist.relative, candidate, cameras[0])
    return Alignment(candidate, WristMount(cameras[0]), dict(support), report)
