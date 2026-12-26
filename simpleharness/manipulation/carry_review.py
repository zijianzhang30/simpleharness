"""Advisory review of a straight, fixed-attitude transfer after a measured lift.

The caller supplies visible payload samples in the measured tool frame and
other surfaces in world coordinates, both at the start of the transfer.
No robot commands, collision certification, or task-specific object models.
"""
from dataclasses import dataclass
from math import ceil, hypot

import numpy as np


@dataclass(frozen=True)
class TransferReview:
    status: str
    first_fraction: float | None
    obstacle_xyz: tuple | None
    lift_m: float | None


def _xyz(value, cloud=False):
    values = np.asarray(value, dtype=float)
    if ((cloud and (values.ndim != 2 or not len(values) or values.shape[1] != 3))
            or (not cloud and values.shape != (3,)) or not np.isfinite(values).all()):
        raise ValueError('Expected finite nonempty XYZ data in metres')
    return values


def _first_near(tree, samples, start, end, margin):
    """Conservative sampling along a translation of the visible surface.

    For a closest approach inside a segment, the nearest sample is at most
    half a step away along the path. Both endpoints are also evaluated.
    """
    delta = end - start
    length = np.linalg.norm(delta)
    count = max(1, ceil(length/.010))
    radius = hypot(margin, length/(2*count))
    for i in range(count+1):
        fraction = i/count
        points = samples + start + fraction*delta
        distances, ids = tree.query(points, distance_upper_bound=radius)
        nearest = distances.argmin()
        if np.isfinite(distances[nearest]):
            return fraction, tuple(tree.data[ids[nearest]].tolist())
    return None


def review_transfer(samples, obstacles, position, rotation, target, *, margin=.015, max_lift=.08):
    """Flag observed surfaces near a rigidly carried object, with a possible staging height.

    Only use this for a single translation with unchanged hand attitude. The
    hint raises the start AND endpoint. It does not reach the original goal.
    Check reach, hand clearance and the new scene before any descent. Visible
    samples give incomplete coverage, especially on the underside of a grasp.
    """
    from scipy.spatial import cKDTree

    points = _xyz(samples, cloud=True)
    environment = _xyz(obstacles, cloud=True)
    start, end = _xyz(position), _xyz(target)
    R = np.asarray(rotation, dtype=float)
    if (R.shape != (3, 3) or not np.isfinite(R).all()
            or not np.allclose(R.T @ R, np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(R), 1, atol=1e-5)):
        raise ValueError('Expected measured tool rotation')
    if not (.001 <= margin <= .05 and 0 <= max_lift <= .15):
        raise ValueError('Invalid review distances')
    travel = end-start
    if not 0 < np.linalg.norm(travel) <= 1:
        raise ValueError('Expected a nonzero local transfer of at most one metre')
    points = points @ R.T
    tree = cKDTree(environment)
    hit = _first_near(tree, points, start, end, margin)
    if hit is None:
        return TransferReview('no_visible_conflict', None, None, None)
    if hit[0] == 0:
        return TransferReview('near_at_start', *hit, None)
    # Rising above a support can be appropriate for travel. Never suggest
    # it for a predominantly vertical insertion, grasp or release approach.
    if np.linalg.norm(travel[:2]) >= max(.04, 2*abs(travel[2])):
        for mm in range(10, int(round(max_lift*1000))+1, 10):
            rise = mm/1000.
            if rise > max_lift:
                break
            offset = np.array([0., 0., rise])
            if _first_near(tree, points, start, start+offset, margin):
                break
            if not _first_near(tree, points, start+offset, end+offset, margin):
                return TransferReview('visible_conflict', *hit, rise)
    return TransferReview('visible_conflict', *hit, None)
