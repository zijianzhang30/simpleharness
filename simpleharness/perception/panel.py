"""Estimate a visible upright plane in a calibrated depth crop, world Z up."""
import numpy as np

from .measure import measure_region


def panel(camera, depth, box):
    """Return visible extents only. Neither endpoint is assumed to be a hinge."""
    box, _, region = measure_region(camera, depth, box)
    unknown = dict(status='insufficient_evidence', box_rc=box)
    if region is None:
        return unknown
    top, left, bottom, right = box
    crop = depth[top:bottom,left:right]
    grid = np.full((*crop.shape,3), np.nan)
    grid[np.isfinite(crop) & (crop > 0)] = region.points
    # A grazing view may show only two adjacent columns of the same face.
    # Require a full 2x2 patch with short edges and two upright triangles.
    a, b = grid[:-1,:-1], grid[:-1,1:]
    c, d = grid[1:,:-1], grid[1:,1:]

    def upright(du, dv):
        n = np.cross(du, dv)
        return ((np.linalg.norm(du,axis=2)<.04) & (np.linalg.norm(dv,axis=2)<.04)
                & (np.abs(n[...,2]) < .35*np.linalg.norm(n,axis=2)))

    patch = upright(b-a, c-a) & upright(c-d, b-d)
    valid = np.zeros(crop.shape, dtype=bool)
    for i in (0,1):
        for j in (0,1):
            valid[i:i+patch.shape[0], j:j+patch.shape[1]] |= patch
    points = grid[valid]
    if len(points) < 35:
        return unknown

    # Vote for a common horizontal normal, then fit just the supported face.
    sample = points[::max(1, len(points)//3000), :2]
    origin = np.median(sample,axis=0)
    sample = sample - origin
    sample = sample[np.max(np.abs(sample),axis=1) < 1.]
    if len(sample) < 30:
        return unknown
    best = 0
    for angle in np.deg2rad(np.arange(0,180,2)):
        axis = np.array([np.cos(angle),np.sin(angle)])
        bins = np.rint((sample @ axis)/.004).astype(int) + 400
        votes = np.convolve(np.bincount(bins), [1,1,1], mode='same')
        i = votes.argmax()
        if votes[i] > best:
            best = votes[i]
            normal, offset = axis, (i-400)*.004
    xy = points[:,:2] - origin
    for _ in range(2):
        face = points[np.abs(xy @ normal - offset) < .007]
        if len(face) < max(30, .50*len(points)):
            return unknown
        normal = np.linalg.eigh(np.cov(face[:,:2],rowvar=False))[1][:,0]
        offset = np.median((face[:,:2]-origin) @ normal)
    center = origin + offset*normal
    if (camera.camera_to_world[:2,3] - center) @ normal < 0:
        normal = -normal
    tangent = np.array([-normal[1],normal[0]])
    along = (face[:,:2]-center) @ tangent
    ends = np.percentile(along,[2,98])
    z = np.percentile(face[:,2],[2,98])
    # Require broad support in both directions, not a thin edge or a vertical post.
    support = np.histogram2d(along,face[:,2],bins=(6,4),range=[ends,z])[0]
    if np.ptp(ends)<.055 or np.ptp(z)<.025 or np.count_nonzero(support)<14:
        return unknown
    return dict(status='candidate',box_rc=box,normal_xy=normal.round(4).tolist(),
                ends_xy_m=(center+ends[:,None]*tangent).round(4).tolist(),
                center_xy_m=(center+ends.mean()*tangent).round(4).tolist(),
                z_range_m=z.round(4).tolist(),support_fraction=round(len(face)/len(points),3))
