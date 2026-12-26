"""Guard confirmed stationary placements against the nominal Panda hand sweep."""
from math import ceil

import numpy as np

from simpleharness.manipulation import so3


GUIDE = """
For a task with several placements, inspect the first object after releasing
and moving the hand clear. If it is in the right place, call
robo.protect(camera, box, z_band) on a tight current depth crop of that object.
Use world heights in z_band to exclude its support. This records a stationary
region. Keep the returned id. If a later move reports protected_region,
try a higher route or approach from the side away from the marked object.
Use separate XYZ or six-value moves while a region is protected.
robo.unprotect(id) removes a region when you intend to move that object
or have checked that it moved. Watch the carried object and arm too.
"""

API = """
robo.protect=lambda camera,box,z_band:request('protect',camera,box,z_band)
robo.unprotect=lambda id:request('unprotect',id)
"""


def _occupancy(points, gap):
    """Padded flange and finger bounds in the Panda grip frame, in metres."""
    x, y, z = points.T
    palm = ((abs(x) <= .035) & (abs(y) <= .108) & (z >= -.127) & (z <= -.027))
    fingers = ((abs(x) <= .016) & (abs(abs(y)-gap/2-.013) <= .017)
               & (z >= -.05) & (z <= .015))
    return int(np.count_nonzero(palm | fingers))


class PlacementGuard:
    """Episode-local, explicitly marked, world-frame regions."""

    def __init__(self):
        self.regions = {}
        self.next_id = 0

    def add(self, region, step):
        if len(self.regions) >= 4:
            raise ValueError('At most four protected regions. Inspect and remove an old region first')
        if region is None:
            return dict(status='insufficient_evidence', id=None)
        if max(region.size) > .35:
            raise ValueError('Use a tighter crop and height band around one stationary object')
        points = region.points
        voxels = np.floor(points/.005)
        points = points[np.unique(voxels, axis=0, return_index=True)[1]]
        if len(points) < 12:
            return dict(status='insufficient_evidence', id=None)
        key = self.next_id
        self.next_id += 1
        self.regions[key] = step, points
        return dict(status='protected', id=key, step=step, center_xyz=region.center,
                    size_xyz=region.size, samples=len(points))

    def remove(self, key):
        if type(key) is not int or key not in self.regions:
            raise ValueError('Use the id of a protected region from this episode')
        del self.regions[key]
        return dict(status='unprotected', id=key)

    def conflict(self, state, path):
        if not self.regions:
            return None
        if len(path) != 1 or len(path[0]) not in (3,6):
            return dict(status='protected_path_unchecked',
                        hint='Use separate XYZ or six-value pose moves around protected regions.')
        target = path[0]
        start = np.asarray(state.eef_pos)
        delta = np.subtract(target[:3], start)
        rotation = so3.measured(state.eef_quat)
        turn = so3.residual(target,state) if len(target)==6 else np.zeros(3)
        travel = np.linalg.norm(delta) + .165*np.linalg.norm(turn)
        if travel < 1e-8:
            return None
        count = min(512, ceil(travel/.005))
        samples = []
        for key, (stamp, points) in self.regions.items():
            if (np.any(points.max(axis=0) < np.minimum(start,target[:3])-.17)
                    or np.any(points.min(axis=0) > np.maximum(start,target[:3])+.17)):
                continue
            initial = _occupancy((points-start) @ rotation, state.gripper_opening)
            # Disregard a small overlap from padding and sparse edge points.
            # Start overlap is permitted only while clearing or holding steady.
            samples.append((key, stamp, points, max(8, ceil(.15*len(points))), initial))
        if not samples:
            return None
        for tick in range(1,count+1):
            fraction = tick/count
            pos = start + fraction*delta
            rot = so3.exp(fraction*turn) @ rotation
            for key, stamp, points, threshold, initial in samples:
                hits = _occupancy((points-pos) @ rot, state.gripper_opening)
                if hits >= threshold and hits > initial+max(2, ceil(.02*len(points))):
                    return dict(status='protected_region', region_id=key, marked_step=stamp,
                                first_fraction=round(fraction,3),
                                hint='Raise or change approach to avoid the confirmed placement.')
        return None
