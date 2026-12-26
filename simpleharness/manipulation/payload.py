"""Two-frame, category-independent payload estimation for the LIBERO Panda."""
from dataclasses import dataclass

import numpy as np

from . import so3
from .planning import PlanRejected, cloud


@dataclass(frozen=True)
class Payload:
    obstacles: np.ndarray  # world coordinates
    samples: np.ndarray    # grip coordinates, current visible object
    spheres: np.ndarray    # grip coordinates, xyz + radius
    support: float         # fraction of fixed samples matching the closing frame
    wrist_count: int = 0


class _InsufficientEvidence(PlanRejected):
    """Only ambiguous fixed-view motion evidence can trigger wrist fusion."""


def panda_hand_mask(local, gap):
    """Approximate Panda visual meshes in the measured grip-site frame."""
    x, y, z = local.T
    fingers = (abs(x) <= .017) & (abs(y) < gap/2+.027) & (z >= -.05) & (z < .014)
    # Palm underside is 31 mm behind the grip site, plus calibration tolerance.
    palm = (abs(x) < .035) & (abs(y) < .108) & (z < -.024) & (z > -.127)
    return fingers | palm


def _observe(state, views):
    if len(views) != 1 or not .004 <= state.gripper_opening < .07:
        raise PlanRejected("expected fixed depth and a measured grasp")
    points = cloud(*views[0], voxel=.003)
    local = (points-state.eef_pos) @ so3.measured(state.eef_quat)
    hand = panda_hand_mask(local, state.gripper_opening)
    nearby = ~hand & (local[:, 2] > -.065) & (np.linalg.norm(local, axis=1) < .22)
    return points, local, hand, nearby


def _envelope(samples, gap):
    """Cover observed points and the grasp span using four Panda sphere slots."""
    points = np.vstack((samples, [[0, gap/2, 0], [0, -gap/2, 0]], np.zeros(3)))
    # Bisect the widest group in its principal direction. Reassign to nearest
    # centers, then bound every sample, including outliers, with 5 mm padding.
    groups = [points]
    while len(groups) < 4:
        group = groups.pop(np.argmax([np.linalg.norm(np.ptp(g, axis=0)) for g in groups]))
        centered = group-group.mean(axis=0)
        axis = np.linalg.eigh(centered.T @ centered)[1][:, -1]
        projection = centered @ axis
        left = projection < (projection.min()+projection.max())/2
        if not left.any() or left.all():
            raise PlanRejected("degenerate payload geometry")
        groups.extend((group[left], group[~left]))
    for _ in range(5):
        centers = np.array([(g.min(axis=0)+g.max(axis=0))/2 for g in groups])
        labels = np.linalg.norm(points[:, None]-centers, axis=2).argmin(axis=1)
        groups = [points[labels == i] for i in np.unique(labels)]
    # Reassign once more using the final centers, then tighten each enclosing
    # ball. The box midpoint can greatly overestimate the extent of an arc.
    centers = np.array([(g.min(axis=0)+g.max(axis=0))/2 for g in groups])
    labels = np.linalg.norm(points[:, None]-centers, axis=2).argmin(axis=1)
    result = []
    for i in np.unique(labels):
        group = points[labels == i]
        center, best = centers[i], np.inf
        for k in range(80):
            distances = np.linalg.norm(group-center, axis=1)
            farthest = distances.argmax()
            if distances[farthest] < best:
                best_center, best = center, distances[farthest]
            center = center + (group[farthest]-center)/(k+2)
        result.append([*best_center, best+.005])
    return np.asarray(result)


def estimate_payload(grasp, state, views):
    """Match closing and lifted observations in both world and grip frames.

    A newly revealed surface can change depth without following the hand.
    Views are fixed first, then optional synchronized wrist depth. The wrist
    can corroborate ambiguous motion, but cannot replace the fixed scene.
    """
    first, initial_views = grasp
    if (first.step >= state.step or np.linalg.norm(np.subtract(state.eef_pos, first.eef_pos)) < .04
            or abs(first.gripper_opening-state.gripper_opening) >= .004):
        raise PlanRejected("insufficient motion baseline or changed grasp")
    if len(initial_views) != len(views) or len(views) not in (1, 2):
        raise PlanRejected("expected paired fixed or fixed and wrist depth")
    initial = _observe(first, initial_views[:1])
    current = _observe(state, views[:1])
    try:
        return _segment(initial, current, state, views[0])
    except _InsufficientEvidence:
        if len(views) == 1:
            raise
    wrist = _wrist_matches(first, initial_views, state, views)
    return _segment(initial, current, state, views[0], wrist)


def recheck_raised_payload(verified_state, verified, state, fixed_view):
    """Register a verified payload against fresh depth after a short vertical lift."""
    from scipy.spatial import cKDTree

    dx, dy, dz = np.subtract(state.eef_pos, verified_state.eef_pos)
    rotation = so3.measured(state.eef_quat)
    change = so3.log(rotation @ so3.measured(verified_state.eef_quat).T)
    if (state.step <= verified_state.step or not .02 <= dz <= .10 or np.hypot(dx, dy) > .012
            or np.linalg.norm(change) > .10
            or abs(state.gripper_opening-verified_state.gripper_opening) >= .004):
        raise PlanRejected("expected a short vertical lift with a stable grasp")
    points, local, hand, nearby = _observe(state, [fixed_view])
    candidates = local[nearby]
    if len(candidates) < 60:
        raise PlanRejected("insufficient current payload depth")
    radius = .008
    support = float(np.mean(cKDTree(candidates).query(verified.samples)[0] < radius))
    if support < .80:
        raise PlanRejected("verified payload does not match the raised observation")
    matching = cKDTree(verified.samples).query(candidates)[0] < radius
    if np.count_nonzero(matching) < 60:
        raise PlanRejected("insufficient observed payload support")
    obstacles = ~hand
    matched_ids = np.flatnonzero(nearby)[matching]
    static_gap = cKDTree(verified.obstacles).query(points[matched_ids])[0]
    # Avoid attributing a fixed surface already seen at the previous pose
    # to the object simply because it lies close to the predicted shape.
    explained = static_gap > .009
    if np.mean(explained) < .70:
        raise PlanRejected("raised matches overlap earlier fixed geometry")
    obstacles[matched_ids[explained]] = False
    if not obstacles.any():
        raise PlanRejected("missing background after payload registration")
    return Payload(points[obstacles], verified.samples, verified.spheres, support)


def _wrist_matches(first, initial_views, state, views):
    """A wrist camera moves with the tool. Check the mount at both exposures."""
    from scipy.spatial import cKDTree
    from simpleharness.perception.wrist_calibration import hand_pose

    (fixed, depth), (camera, wrist_depth) = views
    (previous, old_depth), (anchor, old_wrist) = initial_views
    relative = np.linalg.inv(hand_pose(state.eef_pos, state.eef_quat)) @ camera.camera_to_world
    base = np.linalg.inv(hand_pose(first.eef_pos, first.eef_quat)) @ anchor.camera_to_world
    if (depth.shape != old_depth.shape or wrist_depth.shape != old_wrist.shape
            or not np.allclose(fixed.camera_to_world, previous.camera_to_world)
            or not np.allclose(fixed.raster_intrinsics, previous.raster_intrinsics)
            or not np.allclose(relative, base, atol=1e-5)
            or not np.allclose(camera.raster_intrinsics, anchor.raster_intrinsics)
            or np.array_equal(depth, old_depth, equal_nan=True)
            or np.array_equal(wrist_depth, old_wrist, equal_nan=True)):
        raise PlanRejected("inconsistent calibration or repeated depth")
    _, prior, _, region = _observe(first, initial_views[1:])
    _, local, _, nearby = _observe(state, views[1:])
    candidates = local[nearby]
    distance = cKDTree(prior[region]).query(candidates)[0]
    matched = candidates[distance < .006]
    if len(matched) < 30:
        raise PlanRejected("insufficient wrist correspondence")
    return matched


def _project(cam, points):
    local = (points-cam.camera_to_world[:3, 3]) @ cam.camera_to_world[:3, :3]
    pixels = local @ cam.raster_intrinsics.T
    return pixels[:, :2]/pixels[:, 2:], local[:, 2]


def _segment(initial, current, state, fixed, wrist=None):
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    old, prior, prior_hand, region = initial
    points, local, hand, nearby = current
    cam, depth = fixed
    ids = np.flatnonzero(nearby)
    moved = cKDTree(old).query(points[ids])[0] > .009
    if (wrist is None and moved.sum() < 60) or not region.any():
        raise _InsufficientEvidence("insufficient moving depth")
    candidates = local[ids]
    distance, source = cKDTree(prior[region]).query(candidates)
    supported = distance < .011
    tree = cKDTree(candidates)
    graph = tree.sparse_distance_matrix(tree, .014, output_type="coo_matrix")
    count, labels = connected_components(graph, directed=False)
    sizes = np.bincount(labels, minlength=count)
    votes = np.bincount(labels, weights=supported, minlength=count)
    # Score whole components. Part of a lifted object can occupy the old
    # wrist's world position, so individual static matches are ambiguous.
    changed = np.bincount(labels, weights=moved, minlength=count)
    selected = (sizes >= 6) & (votes >= .6*sizes) & (changed >= .55*sizes)
    if wrist is not None:
        # A lifted surface may replace a formerly visible part of the arm.
        # Require evidence at its former location plus a second viewpoint.
        corroborated = cKDTree(wrist).query(candidates)[0] < .012
        # Confirm free space along the former ray. Occlusion and missing
        # depth must not count as evidence that the surface has moved away.
        uv, z = _project(cam, old[region][source])
        u, v = np.rint(uv).astype(int).T
        vacated = np.isfinite(depth[v, u]) & (depth[v, u] > z+.009)
        moving = moved | (supported & vacated)
        both = np.bincount(labels, weights=corroborated & moving, minlength=count)
        motion = np.bincount(labels, weights=moving, minlength=count)
        agreement = np.bincount(labels, weights=supported | corroborated, minlength=count)
        rescued = ((both >= 20) & (both >= .25*sizes) & (motion >= .55*sizes)
                   & (agreement >= .6*sizes))
        selected |= rescued
    # Both sides of the gripper may be visible but disconnected in depth.
    near = np.linalg.norm(candidates, axis=1) <= .045
    roots = selected & (np.bincount(labels[near], minlength=count) > 0)
    if not roots.any():
        raise _InsufficientEvidence("no moving component at grasp")
    distance = cKDTree(candidates[roots[labels]]).query(candidates)[0]
    selected &= np.bincount(labels[distance < .035], minlength=count) > 0
    if wrist is not None and not (selected & rescued).any():
        raise PlanRejected("no corroborated moving component")
    keep = selected[labels]
    samples = candidates[keep]
    if (len(samples) < 60 or np.linalg.norm(samples, axis=1).min() > .045
            or np.ptp(samples, axis=0).max() < .035
            or np.linalg.norm(samples, axis=1).max() > .21):
        raise _InsufficientEvidence("unverified moving object near grasp")
    # Depth samples at the fingertip boundary can straddle the hand mask
    # between views. Include such fragments in the fitted volume only after
    # independently identifying the object. Never accept them as grasp evidence.
    x, y, z = candidates.T
    tips = ((abs(x) < .017) & (abs(abs(y)-state.gripper_opening/2) < .027)
            & (z >= .014) & (z < .020) & moved & (distance < .035))
    if tips.any() and prior_hand.any():
        matches = cKDTree(prior[prior_hand]).query(candidates[tips])[0] < .011
        tip_count = np.bincount(labels[tips], minlength=count)
        tip_votes = np.bincount(labels[tips], weights=matches, minlength=count)
        fragments = (tip_count == sizes) & (tip_votes >= .6*sizes)
        keep |= fragments[labels]
        samples = candidates[keep]
    # A cropped object cannot be bounded from the current view.
    uv, _ = _project(cam, points[ids[keep]])
    if np.any(uv < 1) or np.any(uv >= [cam.width-1, cam.height-1]):
        raise PlanRejected("payload clipped by image boundary")
    obstacles = ~hand
    obstacles[ids[keep]] = False
    if not obstacles.any():
        raise PlanRejected("missing background after payload segmentation")
    extra = 0
    if wrist is not None:
        # Extend only the supported object. Wrist points never carve the scene.
        close = cKDTree(samples).query(wrist)[0] < .035
        extra = int(close.sum())
        if extra < 30:
            raise PlanRejected("wrist evidence disconnected from payload")
        samples = np.vstack((samples, wrist[close]))
    return Payload(points[obstacles], samples, _envelope(samples, state.gripper_opening),
                   float(supported[keep].mean()), extra)


def fuse_payload(current, history, gap):
    """Keep earlier visible surfaces in grip coordinates without carving the scene."""
    if history is None:
        return current
    samples = np.vstack((current.samples, history))
    return Payload(current.obstacles, samples, _envelope(samples, gap),
                   current.support, current.wrist_count)


def check_goal_visibility(camera, samples, position, rotation):
    """Reject a goal that would crop known payload points in the next fixed view."""
    pixels, depth = _project(camera, samples @ rotation.T + position)
    if (np.any(depth <= 0) or not np.isfinite(pixels).all() or np.any(pixels < 1)
            or np.any(pixels >= [camera.width-1, camera.height-1])):
        raise PlanRejected("payload would leave the fixed image at goal, keep it nearer image center")
