"""Estimate a fixed pinhole camera from empty-gripper RGB pairs and measured TCPs.

This runs on the host. It neither commands the robot nor reads simulator geometry.
Pixel order is (row, column), lengths in metres, quaternions in xyzw order.
"""

from dataclasses import dataclass
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .geometry import Camera


@dataclass(frozen=True)
class Landmark:
    xyz: tuple
    pixel_rc: tuple
    size_hw: tuple
    camera: str = "agentview"


@dataclass(frozen=True)
class Calibration:
    camera: Camera
    check_errors_px: tuple
    reused: bool
    fit_count: int


def _counts(mask, radius):
    """Box sums using an integral image."""
    r = radius
    integral = np.pad(mask, ((r+1, r), (r+1, r))).cumsum(0).cumsum(1)
    s = 2*r + 1
    return integral[s:, s:] - integral[:-s, s:] - integral[s:, :-s] + integral[:-s, :-s]


def gripper_landmark(opened, closed):
    """A proxy for the Panda grasp site from a stationary open/close pair.

    Requires a static scene and an empty gripper. The visible change centre
    can be systematically displaced from the physical grip site.
    """
    a, b = opened.state, closed.state
    if opened.camera != "agentview" or opened.camera != closed.camera:
        raise ValueError("expected two fixed agentview frames")
    if b.step <= a.step or a.terminated or b.terminated or a.truncated or b.truncated:
        raise ValueError("need ordered observations from a live episode")
    if not (.070 <= a.gripper_opening <= .085 and 0 <= b.gripper_opening <= .006):
        raise ValueError("expected a fully open then empty closed Panda gripper")
    xyz = np.asarray([a.eef_pos, b.eef_pos], float)
    quat = np.asarray([a.eef_quat, b.eef_quat], float)
    if (xyz.shape != (2, 3) or quat.shape != (2, 4) or not np.isfinite(xyz).all()
            or not np.allclose(np.linalg.norm(quat, axis=1), 1, atol=1e-3)):
        raise ValueError("invalid measured pose")
    quat /= np.linalg.norm(quat, axis=1, keepdims=True)
    if np.linalg.norm(xyz[0]-xyz[1]) > .002 or abs(quat[0] @ quat[1]) < np.cos(np.deg2rad(.5)):
        raise ValueError("the arm drifted during finger motion")
    left, right = opened.rgb, closed.rgb
    if (left.shape != right.shape or left.ndim != 3 or left.shape[2] != 3
            or left.dtype != np.uint8 or right.dtype != np.uint8):
        raise ValueError("expected equal-size uint8 RGB images")
    mask = np.abs(left.astype(np.int16) - right).mean(axis=2) > 16
    mask &= _counts(mask, 1) >= 5
    points = np.argwhere(mask & (_counts(mask, 4) >= 9))
    if not 20 <= len(points) <= mask.size * .05:
        raise ValueError("insufficient or widespread image change")
    # Reject isolated changes from slight movement of the rest of the arm.
    distances = np.linalg.norm(points - np.median(points, axis=0), axis=1)
    nearby = points[distances < .16 * min(mask.shape)]
    if (len(nearby) < max(20, .65 * len(points)) or np.ptp(nearby, axis=0).max() < 8
            or (nearby <= 0).any() or (nearby >= np.array(mask.shape)-1).any()):
        raise ValueError("ambiguous or clipped gripper change")
    # Pixel centres lie half a unit from raster edges.
    rc = np.quantile(nearby, [.025, .975], axis=0).mean(0) + .5
    return Landmark(tuple(xyz.mean(0)), tuple(rc), mask.shape, opened.camera)


def _arrays(points, reference, minimum):
    if len(points) < minimum:
        raise ValueError(f"need at least {minimum} distinct gripper poses")
    if any(p.camera != reference.camera or p.size_hw != reference.size_hw for p in points):
        raise ValueError("camera or image size changed")
    xyz = np.array([p.xyz for p in points], float)
    rc = np.array([p.pixel_rc for p in points], float)
    if (xyz.shape != (len(points), 3) or rc.shape != (len(points), 2)
            or not np.isfinite(xyz).all() or not np.isfinite(rc).all()
            or (rc < 0).any() or (rc >= reference.size_hw).any()):
        raise ValueError("invalid landmark or out-of-frame pixel")
    d = np.linalg.norm(xyz[:, None] - xyz[None, :], axis=2)
    if np.any(d[np.triu_indices(len(points), 1)] < .005):
        raise ValueError("repeated sample positions")
    spread = np.linalg.svd(xyz - xyz.mean(0), compute_uv=False)
    pixels = np.linalg.svd(rc - rc.mean(0), compute_uv=False)
    if (spread[-1] < max(.01, .05 * spread[0])
            or pixels[-1] < .025 * min(reference.size_hw) * np.sqrt(len(points))):
        raise ValueError("insufficient coverage, use different heights and lateral positions")
    return xyz, rc


def _rotation(v):
    x, y, z = v
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    t = np.linalg.norm(v) / np.pi
    return np.eye(3) + np.sinc(t)*skew + .5*np.sinc(t/2)**2*(skew @ skew)


def _initial(x, uv):
    """Normalized direct linear transform, projected onto a pinhole model."""
    h = np.c_[x, np.ones(len(x))]
    z = np.zeros_like(h)
    equations = np.vstack([np.c_[h, z, -h*uv[:, 0, None]], np.c_[z, h, -h*uv[:, 1, None]]])
    p = np.linalg.svd(equations, full_matrices=False)[2][-1].reshape(3, 4)
    det = np.linalg.det(p[:, :3])
    if abs(det) < 1e-12:
        raise ValueError("degenerate camera fit")
    p = p * np.sign(det) / np.linalg.norm(p[2, :3])
    focal = np.linalg.norm(p[:2, :3]) / np.sqrt(2.)
    p[:2] /= focal
    u, _, vt = np.linalg.svd(p[:, :3])
    return u @ vt, p[:, 3], focal


def _refine(x, uv, initial, *, fixed=False):
    """Robust least squares on rotation, translation and optional log focal length."""
    r, t, f = initial
    n = 6 if fixed else 7
    if fixed:
        f = 1.  # uv has already been normalized using the supplied camera matrix.

    def residual(r, t, f):
        d = x @ r.T + t
        if np.min(d[:, 2]) <= .1 or not .1 < f < 10:
            raise ValueError("invalid depth or focal length")
        return f*d[:, :2]/d[:, 2:] - uv

    def update(h):
        focal = f if fixed else f*np.exp(np.clip(h[6], -2., 2.))
        return _rotation(h[:3]) @ r, t + h[3:6], focal

    for _ in range(40):
        e = residual(r, t, f)
        j = np.stack([(residual(*update(h))-e).ravel() for h in 1e-6*np.eye(n)], 1)/1e-6
        w = 1 / np.sqrt(1 + (np.linalg.norm(e, axis=1)/.006)**2)
        scale = np.repeat(np.sqrt(w), 2)
        step, _, rank, _ = np.linalg.lstsq(j*scale[:, None], -e.ravel()*scale, rcond=None)
        if rank < n:
            raise ValueError("camera constraints are singular")
        if np.linalg.norm(step) < 1e-7:
            break
        for alpha in (1., .5, .25, .125, .0625):
            proposal = update(alpha*step)
            try:
                q = residual(*proposal)
            except ValueError:
                continue
            if np.sum(w[:, None]*q**2) < np.sum(w[:, None]*e**2):
                r, t, f = proposal
                break
        else:
            break
    return r, t, f


def _fit(xyz, rc, size_hw, intrinsics):
    h, w = size_hw
    if intrinsics is None:
        uv = (rc[:, ::-1] - np.array([w, h])*.5) / max(h, w)
    else:
        uv = np.linalg.solve(intrinsics, np.c_[rc[:, ::-1], np.ones(len(rc))].T).T[:, :2]
    centre = xyz.mean(0)
    spread = np.sqrt(np.mean(np.sum((xyz-centre)**2, axis=1)))
    x = (xyz-centre) / spread
    r, t, f = _refine(x, uv, _initial(x, uv), fixed=intrinsics is not None)
    if intrinsics is None:
        f *= max(h, w)
        intrinsics = [[f, 0, w/2], [0, f, h/2], [0, 0, 1]]
    tr = np.eye(4)
    tr[:3, :3] = r.T
    tr[:3, 3] = centre - r.T @ t * spread
    return Camera(intrinsics, tr, w, h)


def _errors(camera, xyz, rc):
    predictions = [camera.project(x)[:2] for x in xyz]
    return np.linalg.norm(predictions - rc, axis=1)


def _validate(camera, check):
    errors = _errors(camera, *check)
    if not np.isfinite(errors).all() or np.median(errors) > 2 or np.max(errors) > 3:
        raise ValueError("camera failed independent reprojection checks")
    return tuple(map(float, errors))


def _write(path, key, camera):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(key=key, k=camera.intrinsics.tolist(), pose=camera.camera_to_world.tolist())
    with NamedTemporaryFile("w", dir=path.parent, delete=False) as out:
        temp = Path(out.name)
        json.dump(payload, out, allow_nan=False)
    try:
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def calibrate(training, checks, *, cache=None, rig=None, intrinsics=None):
    """Use fresh check poses before accepting a saved camera or a new fit.

    Both inputs are iterables of Landmark. A lazy training iterable is consumed
    only on a cache miss. Use new check observations for every live startup.
    Supply the rectified RGB intrinsics at the actual observation resolution
    to keep them fixed and estimate only the robot-to-camera transform.
    """
    checks = list(checks)
    if not checks or checks[0].camera != "agentview":
        raise ValueError("fixed agentview check observations required")
    ref = checks[0]
    check = _arrays(checks, ref, 4)
    h, w = ref.size_hw
    if intrinsics is not None:
        intrinsics = Camera(intrinsics, np.eye(4), w, h).intrinsics
        if (intrinsics[1, 0] != 0 or not 0 <= intrinsics[0, 2] < w
                or not 0 <= intrinsics[1, 2] < h):
            raise ValueError("invalid RGB intrinsics for this resolution")
    if cache is not None:
        if not isinstance(rig, str) or not rig.strip():
            raise ValueError("provide a unique rig identifier for caching")
        path = Path(cache)
        key = ["panda-pinhole-v1", rig, ref.camera, h, w]
        if intrinsics is not None:
            key.append(intrinsics.tolist())
        try:
            data = json.loads(path.read_bytes())
            if data["key"] == key:
                camera = Camera(data["k"], data["pose"], w, h)
                if intrinsics is not None and not np.array_equal(camera.intrinsics, intrinsics):
                    raise ValueError("cached intrinsics mismatch")
                return Calibration(camera, _validate(camera, check), True, 0)
        except (FileNotFoundError, ValueError, TypeError, KeyError, np.linalg.LinAlgError):
            pass  # Missing, invalid or moved. Do not return the old transform.
    points = list(training)
    xyz, rc = _arrays(points, ref, 10)
    if np.any(np.linalg.norm(xyz[:, None] - check[0][None, :], axis=2) < .005):
        raise ValueError("training and check locations overlap")
    camera = _fit(xyz, rc, (h, w), intrinsics)
    if np.quantile(_errors(camera, xyz, rc), .9) > 3:
        raise ValueError("inconsistent training landmarks")
    result = Calibration(camera, _validate(camera, check), False, len(points))
    if cache is not None:
        _write(path, key, camera)
    return result


def on_plane(camera, pixel_rc, height_m):
    """Intersect a camera ray with a known horizontal plane in the robot frame."""
    origin = camera.camera_to_world[:3, 3]
    direction = camera.camera_to_world[:3, :3] @ camera.ray(pixel_rc)
    if not np.isfinite(height_m) or abs(direction[2]) < 1e-3 * np.linalg.norm(direction):
        raise ValueError("a known finite height and non-parallel ray are required")
    depth = (float(height_m) - origin[2]) / direction[2]
    return camera.back_project(pixel_rc, depth)
