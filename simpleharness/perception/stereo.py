"""Horizontal surface estimates from synchronized calibrated RGB views, in metres."""
import numpy as np
from scipy.ndimage import map_coordinates

from .geometry import triangulate
from .self_calibration import on_plane


def _levels(bounds, step):
    lo, hi = bounds
    if not np.isfinite([lo, hi]).all() or not .03 <= hi-lo <= 2.:
        raise ValueError("expected a finite height search interval, 0.03 to 2 metres")
    return np.arange(lo, hi, max(step, (hi-lo)/400))


def rays(camera, rc):
    rc = np.asarray(rc, float)
    uv1 = np.concatenate([rc[..., ::-1], np.ones_like(rc[..., :1])], axis=-1)
    return uv1 @ (camera.camera_to_world[:3, :3] @ np.linalg.inv(camera.raster_intrinsics)).T


def _gray(image):
    return np.asarray(image, np.float32) @ np.array([.299, .587, .114], np.float32)


def _sample(image, rc):
    return map_coordinates(image, np.moveaxis(rc, -1, 0), order=1, cval=np.nan)


def _matches(source, other, cameras, images, centers, levels):
    """Sweep small horizontal patches along reference rays and check match uniqueness."""
    a, b = cameras[source], cameras[other]
    offsets = np.mgrid[-4:5:2, -4:5:2].reshape(2, -1).T
    pixels = centers[:, None, :] + offsets
    ref = _sample(_gray(images[source]), pixels)
    origin = a.camera_to_world[:3, 3]
    delta = origin - b.camera_to_world[:3, 3]
    dirs = rays(a, pixels)
    good = (np.std(ref, axis=1) > 3) & (dirs[..., 2] < -.05).all(axis=1)
    mid = dirs[:, len(offsets)//2]
    good &= np.linalg.norm(np.cross(mid, delta), axis=1) > .06 * np.linalg.norm(mid, axis=1)
    if not good.any():
        return []
    dirs = dirs[good]
    ref = ref[good]
    ref_mean = ref.mean(axis=1, keepdims=True)
    ref -= ref_mean
    # Plane-induced homography, written as a linear function of candidate height.
    projection = b.camera_to_world[:3, :3] @ b.raster_intrinsics.T
    slope = (dirs / dirs[..., 2:]) @ projection
    uvw = delta @ projection + (levels[:, None, None, None] - origin[2]) * slope
    valid = (uvw[..., 2] > .02).all(axis=-1) & (levels[:, None] < origin[2])
    rc = uvw[..., 1::-1] / np.maximum(uvw[..., 2:], .02)
    other_patch = _sample(_gray(images[other]), rc)
    mean = other_patch.mean(axis=-1, keepdims=True)
    other_patch -= mean
    norm = np.linalg.norm(other_patch, axis=-1) * np.linalg.norm(ref, axis=-1)
    corr = (other_patch * ref).sum(axis=-1) / np.maximum(norm, .01)
    score = corr - np.abs(mean[..., 0] - ref_mean[:, 0]) / 150
    score[~valid | ~np.isfinite(score)] = -2
    best = np.argmax(score, axis=0)
    result = []
    for j, (idx, center) in enumerate(zip(best, centers[good])):
        if not 0 < idx < len(levels)-1 or score[idx, j] < .70:
            continue
        away = np.abs(levels - levels[idx]) > .012
        if score[idx, j] - np.max(score[away, j], initial=-2) < .08:
            continue
        low, peak, high = score[idx-1:idx+2, j]
        if min(low, high) <= -2:
            continue
        frac = .5 * (low-high) / min(low+high-2*peak, -1e-6)
        z = float(levels[idx] + frac * (levels[1] - levels[0]))
        result.append((tuple(center), z, float(peak), other))
    return result


def _edge_height(image, camera, far_y, levels):
    """Look for a coherent colour step at the far rim of a known rectangular table."""
    cx = camera.width / 2
    rows = np.array([camera.project([0., far_y, z])[0] for z in levels])
    # A single raster row is meaningful only for a level, front-facing camera.
    if abs(camera.project([.3, far_y, levels[0]])[0] - rows[0]) > 1:
        return None
    start = max(3, int(rows.min()))
    stop = min(camera.height - 2, int(rows.max()) + 1)
    if stop - start < 10:
        return None
    band = np.asarray(image, float)
    strength = np.array([np.linalg.norm(np.median(
        (band[r:r+3] - band[r-3:r]).mean(axis=0), axis=0)) for r in range(start, stop)])
    i = int(strength.argmax())
    others = strength[np.abs(np.arange(len(strength))-i) > 4]
    if i < 2 or i >= len(strength)-2 or strength[i] < 10 or strength[i] < 2 * others.max():
        return None
    origin = camera.camera_to_world[:3, 3]
    ray = rays(camera, [start+i-.5, cx-.5])
    if abs(ray[1]) < 1e-4:
        return None
    t = (far_y-origin[1])/ray[1]
    z = float(origin[2] + t*ray[2])
    return round(z, 5) if t > 0 and levels[0] < z < levels[-1] else None


def table_height(images, cameras, source='head', bounds=(.54, .80), far_y=None):
    """Require spatially distributed support for a single plane. Abstain on weak texture."""
    h, w = images[source].shape[:2]
    stride = max(9, int(np.ceil(np.sqrt(h*w/1000))))
    centers = np.mgrid[10:h-8:stride, 10:w-8:stride].reshape(2, -1).T
    levels = _levels(bounds, .003)
    matches = []
    for name in cameras:
        if name != source:
            for start in range(0, len(centers), 160):
                matches.extend(_matches(source, name, cameras, images, centers[start:start+160], levels))
    counts = np.zeros(len(levels), int)
    for _, z, _, _ in matches:
        counts += np.abs(levels-z) <= .005
    mode = levels[np.argmax(counts)]
    support = {p:z for p,z,_,_ in matches if abs(z-mode) <= .005}
    out = dict(z=None, support=len(support), matches=len(matches))
    # A broad strip across a low work surface may occupy few image rows.
    # Accept narrow support only with many independent pixels and a dominant peak.
    broad = len(support) >= 24 and counts.max() >= .60 * len(matches)
    spread = np.array([.09, .38]) if broad else np.array([.16, .16])
    if (len(support) < 6 or counts.max() < .33*len(matches)
            or np.max(counts[np.abs(levels-mode) > .015], initial=0) >= .75 * counts.max()
            or np.any(np.ptp(list(support), axis=0) < np.array([h, w]) * spread)):
        if far_y is not None and not broad:
            edge = _edge_height(images[source], cameras[source], far_y, levels)
            if edge is not None:
                return dict(out, z=edge, method='edge')
        return dict(out, method='unknown', reason='insufficient_plane_consensus')
    out['method'] = 'stereo'
    out['z'] = round(float(np.median(list(support.values()))), 5)
    return out


def surface(images, cameras, source, pixel, bounds=(.54, 1.22)):
    """A single textured, roughly horizontal patch. Never substitute the floor."""
    cam = cameras[source]
    rc = cam.check_pixel(pixel)
    origin = cam.camera_to_world[:3, 3]
    matches = []
    for name in cameras:
        if name != source:
            matches.extend(_matches(source, name, cameras, images, np.array([rc]),
                                    _levels(bounds, .002)))
    if not matches:
        return dict(xyz=None, reason='no_unique_patch_match')
    if np.ptp([m[1] for m in matches]) > .008:
        return dict(xyz=None, reason='views_disagree')
    z = np.mean([m[1] for m in matches])
    ray = rays(cam, rc)
    return dict(xyz=(origin + ray*((z-origin[2])/ray[2])).tolist(),
                matches=[m[3] for m in matches], score=min(m[2] for m in matches))


def locate(images, cameras, source, pixel, *, depth=None, z=None, pair=None, bounds=(.54, 1.22)):
    """Use one explicit cue or match RGB. No hidden fallbacks when evidence fails.

    Camera intrinsics refer to zero-based pixel centres. Depth is aligned, optical
    and in metres. Caller must supply synchronized frames from stationary objects.
    """
    if sum(v is not None for v in (depth, z, pair)) > 1:
        raise ValueError('choose depth, plane, or correspondence')
    cam = cameras[source]
    rc = cam.check_pixel(pixel)
    if depth is not None:
        depth = np.asarray(depth)
        if depth.shape != (cam.height, cam.width) or not all(v.is_integer() for v in rc):
            raise ValueError('expected an integer pixel on the aligned depth raster')
        value = depth[tuple(map(int, rc))]
        if not np.isfinite(value) or value <= 0:
            return dict(xyz=None, reason='invalid_depth')
        return dict(xyz=cam.back_project(rc, value), method='depth')
    if pair is not None:
        other, point = pair
        result = triangulate(cam, rc, cameras[other], point)
        return dict(xyz=result.xyz, method='triangulation', reason=result.reason,
                    ray_gap_m=result.ray_gap_m, angle_deg=result.angle_deg)
    if z is not None:
        return dict(xyz=on_plane(cam, rc, float(z)), method='plane')
    return dict(method='patch', **surface(images, cameras, source, rc, bounds))
