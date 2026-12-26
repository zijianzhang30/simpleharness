"""Advisory review of a single-segment transfer after a measured lift.

The caller supplies visible payload samples in the measured tool frame and
other surfaces in world coordinates, both at the start of the transfer.
No robot commands, collision certification, or task-specific object models.
"""
from dataclasses import dataclass
from math import ceil, hypot

import numpy as np

from . import so3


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


def _rotation_matrix(value):
    matrix = np.asarray(value, dtype=float)
    if (matrix.shape != (3, 3) or not np.isfinite(matrix).all()
            or not np.allclose(matrix.T @ matrix, np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(matrix), 1, atol=1e-5)):
        raise ValueError('Expected a proper tool rotation')
    return matrix


def _first_near(tree, samples, start, end, margin, rotation_vector=None):
    """Sample the visible surface along the translation and shortest rotation."""
    delta = end - start
    length = np.linalg.norm(delta)
    angle = np.linalg.norm(rotation_vector) if rotation_vector is not None else 0.
    arc_length = angle * np.linalg.norm(samples, axis=1).max() if angle else 0.
    count = max(1, ceil((length + arc_length)/.010))
    # Curved trajectories may curve away from the closest approach. Use a
    # triangle bound on intersample displacement. Straight paths use Pythagoras.
    radius = margin+(length+arc_length)/(2*count) if angle else hypot(margin, length/(2*count))
    for i in range(count+1):
        fraction = i/count
        rotated = samples @ so3.exp(fraction*rotation_vector).T if angle else samples
        points = rotated + start + fraction*delta
        distances, ids = tree.query(points, distance_upper_bound=radius)
        nearest = distances.argmin()
        if np.isfinite(distances[nearest]):
            return fraction, tuple(tree.data[ids[nearest]].tolist())
    return None


def review_transfer(samples, obstacles, position, rotation, target, *,
                    target_rotation=None, margin=.015, max_lift=.08):
    """Flag observed surfaces near a rigidly carried object, with a possible staging height.

    With a target rotation, use the same shortest arc as a direct Panda pose
    command. The hint raises both the start and the endpoint.
    Check reach, hand clearance and the new scene before any descent. Visible
    samples give incomplete coverage, especially on the underside of a grasp.
    """
    from scipy.spatial import cKDTree

    points = _xyz(samples, cloud=True)
    environment = _xyz(obstacles, cloud=True)
    start, end = _xyz(position), _xyz(target)
    R = _rotation_matrix(rotation)
    turn = so3.log(_rotation_matrix(target_rotation) @ R.T) if target_rotation is not None else None
    if not (.001 <= margin <= .05 and 0 <= max_lift <= .15):
        raise ValueError('Invalid review distances')
    travel = end-start
    if not 0 < np.linalg.norm(travel) <= 1:
        raise ValueError('Expected a nonzero local transfer of at most one metre')
    points = points @ R.T
    tree = cKDTree(environment)
    hit = _first_near(tree, points, start, end, margin, turn)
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
            if not _first_near(tree, points, start+offset, end+offset, margin, turn):
                return TransferReview('visible_conflict', *hit, rise)
    return TransferReview('visible_conflict', *hit, None)
