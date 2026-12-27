"""Estimate a named part from synchronized RGB masks and BiForge's calibrated rays."""
from itertools import combinations

import numpy as np
from simpleharness.perception.geometry import triangulate


def outline(mask):
    pixels = np.column_stack(np.nonzero(mask))
    if len(pixels) < 10:
        return None
    center = pixels.mean(axis=0)
    values, vectors = np.linalg.eigh(np.cov(pixels.T))
    direction = vectors[:, -1] if values[-1] > 3 * max(values[0], .25) else None
    return dict(pixel=center.tolist(), axis_rc=None if direction is None else direction.tolist(),
                bbox_rc=[pixels.min(axis=0).tolist(), pixels.max(axis=0).tolist()])


def axis_plane(camera, feature):
    if feature['axis_rc'] is None:
        return None
    rc = np.asarray(feature['pixel'])
    d = np.asarray(feature['axis_rc'])
    basis = np.linalg.inv(camera.raster_intrinsics)
    ray = basis @ [rc[1], rc[0], 1.]
    tangent = basis @ [d[1], d[0], 0.]
    normal = camera.camera_to_world[:3, :3] @ np.cross(ray, tangent)
    return normal / np.linalg.norm(normal)


def match(cameras, views, masks):
    candidates = []
    for a, b in combinations(masks, 2):
        tri = triangulate(cameras[a], views[a]['pixel'], cameras[b], views[b]['pixel'],
                          min_angle_deg=10., max_reprojection_px=5.)
        if tri.xyz is None or tri.ray_gap_m > .02:
            continue
        consistent = []
        for name, mask in masks.items():
            try:
                r, c, _ = cameras[name].project(tri.xyz)
            except ValueError:
                continue
            r, c = round(r), round(c)
            if 0 <= r < mask.shape[0] and 0 <= c < mask.shape[1] and mask[r, c]:
                consistent.append(name)
        if a in consistent and b in consistent:
            candidates.append((len(consistent), -max(tri.reprojection_errors_px), tri.angle_deg,
                               a, b, tri, consistent))
    if not candidates:
        return dict(xyz=None, reason='No consistent stereo center. Expose the part to another camera.')
    best = max(candidates, key=lambda v: v[:3])
    _, _, _, a, b, tri, consistent = best
    if any(v[0] == best[0] and np.linalg.norm(np.subtract(v[5].xyz,tri.xyz)) > .035
           for v in candidates):
        return dict(xyz=None, reason='Stereo pairs disagree. Change viewpoint and measure again.')
    planes = [axis_plane(cameras[k], views[k]) for k in consistent]
    axes = [np.cross(x, y) for x,y in combinations([p for p in planes if p is not None], 2)]
    axis = max(axes, key=np.linalg.norm, default=None)
    axis = axis/np.linalg.norm(axis) if axis is not None and np.linalg.norm(axis) > .25 else None
    return dict(xyz=tri.xyz, axis_world=None if axis is None else axis.tolist(),
                cameras=consistent, stereo_pair=[a,b], parallax_deg=tri.angle_deg,
                ray_gap_m=tri.ray_gap_m, reprojection_px=tri.reprojection_errors_px)


class PartMeasurement:
    def __init__(self, client):
        self.client = client
        self.step = None
        self.cache = {}

    def measure(self, step, frames, cameras, label):
        if not isinstance(label,str) or not 0 < len(label.strip()) <= 120:
            raise ValueError('Supply a short visual description of one part.')
        label = label.strip()
        if step != self.step:
            self.step, self.cache = step, {}
        if label in self.cache:
            return self.cache[label]
        views, masks = {}, {}
        for name, rgb in frames.items():
            # Use the native text detector's acceptance floor. Its raw default also
            # returns near-zero-score proposals on cameras showing no target.
            detections = self.client.segment(rgb, text=label, min_score=.25)
            best_score = max((item.score for item in detections), default=0.)
            distinct = []
            for item in sorted(detections, key=lambda x: x.score, reverse=True):
                if item.score < .7 * best_score:
                    continue
                if any(np.count_nonzero(item.mask & m)/max(1,np.count_nonzero(item.mask | m)) >= .75
                       for m in distinct):
                    continue
                if outline(item.mask) is not None:
                    distinct.append(item.mask)
            if len(distinct) == 1:
                masks[name] = distinct[0]
                views[name] = dict(outline(distinct[0]), score=best_score)
            else:
                views[name] = dict(matches=len(distinct))
        result = dict(step=step,label=label,views=views,**match(cameras,views,masks))
        if len(self.cache) < 32:
            self.cache[label] = result
        return result
