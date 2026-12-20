"""Task-independent previews and depth evidence. No action dispatch."""
import numpy as np
if __package__:
    from .r5_kinematics import Reach, matrix, orient
else:
    from r5_kinematics import Reach, matrix, orient


def route(reach, poses):
    """Accumulate minimum joint travel along the previewed IK solutions."""
    previous = reach.joints
    distances = []
    margin = np.inf
    for i, target in enumerate(poses):
        joints = reach.check(*target)
        if joints is None:
            return dict(feasible=False, failed=i, travel=None, legs=distances)
        distances.append(float(np.max(abs(joints - previous))))
        margin = min(margin, 2.5 - np.max(abs(joints)))
        previous = joints
    if not distances:
        raise ValueError('empty pose sequence')
    return dict(feasible=True, travel=sum(distances), legs=distances, margin=float(margin))


def hand(geometry, arm, opening):
    """TCP coordinates. Public arm names are opposite the asset labels on R5."""
    if arm not in ('right','left') or not np.isfinite(opening):
        raise ValueError('invalid arm or opening')
    mount = geometry['left' if arm=='right' else 'right']
    parts = [np.asarray(mount), np.asarray(geometry['palm'])]
    for jaw in geometry['jaws']:
        balls = np.array(jaw['balls'], dtype=float)
        balls[:,:3] += np.array(jaw['axis']) * (.035 * np.clip(opening,0,1))
        parts.append(balls)
    return np.vstack(parts)


def world(balls, pose):
    p, q = pose
    return np.column_stack((balls[:,:3] @ matrix(q).T + p, balls[:,3]))


def separation(moving, fixed):
    """Signed outside clearance to the passive hand's world-aligned boxes."""
    distance = abs(moving[:,None,:3] - fixed[None,:,:3]) - fixed[None,:,3:4]
    # For overlapping centres this is a rejection indicator, not penetration depth.
    np.maximum(distance, 0, out=distance)
    gaps = np.sqrt(np.einsum('ijk,ijk->ij',distance,distance)) - moving[:,None,3]
    return float(np.min(gaps))


def measured(state, arm):
    tcp = state['tcp'][arm]
    return tcp['xyz'], tcp['quat_wxyz']


class Surface:
    """Conservative spherical cover of 4 mm cells containing measured points."""

    def __init__(self, xyz, center):
        xyz = np.asarray(xyz, dtype=float)
        if xyz.ndim not in (2,3) or xyz.shape[-1]!=3:
            raise ValueError('expected Nx3 or HxWx3 obstacle points')
        p = xyz.reshape(-1,3)
        p = p[np.isfinite(p).all(axis=1)]
        if len(p)<20:
            raise ValueError('need at least 20 valid obstacle points')
        p = p[np.max(np.abs(p-center),axis=1)<.4]
        self.voxel = .004
        self.points = (np.unique(np.floor(p/self.voxel),axis=0)+.5)*self.voxel
        self.buffer = np.sqrt(3)*self.voxel/2

    def distance(self, balls, margin=.003):
        # Only count up to the requested margin. Crop to the envelope before
        # testing individual balls. Missing depth still means unobserved space.
        radius = balls[:,3] + self.buffer
        centers = balls[:,:3]
        lo = (centers-radius[:,None]).min(0)-margin
        hi = (centers+radius[:,None]).max(0)+margin
        crop = self.points[np.all((self.points>=lo)&(self.points<=hi),axis=1)]
        if not len(crop):
            return margin
        keep = np.all((centers>=crop.min(0)-radius[:,None]-margin) &
                      (centers<=crop.max(0)+radius[:,None]+margin), axis=1)
        best = margin
        if np.any(keep):
            centers = centers[keep]
            radius = radius[keep]
            for i in range(0,len(crop),512):
                delta = centers[:,None,:] - crop[None,i:i+512,:]
                distance = np.sqrt(np.einsum('ijk,ijk->ij',delta,delta))
                best = min(best, float((distance.min(axis=1)-radius).min()))
        return best


def _support(points, frame, tolerance):
    """Count depth matches and unobstructed empty rays under one hypothesis."""
    camera = frame.calibration
    pose = camera.camera_to_world
    xyz = (points - pose[:3, 3]) @ pose[:3, :3]
    projected = xyz[xyz[:, 2] > 0] @ camera.raster_intrinsics.T
    pixels = np.rint(projected[:, :2] / projected[:, 2:]).astype(int)
    x, y = pixels.T
    inside = (x >= 0) & (x < camera.width) & (y >= 0) & (y < camera.height)
    # Multiple points on a single ray should not inflate the evidence.
    ids = np.flatnonzero(inside)
    ids = ids[np.argsort(projected[ids, 2])]
    _, first = np.unique(y[ids] * camera.width + x[ids], return_index=True)
    ids = ids[first]
    depth = frame.depth[y[ids], x[ids]]
    error = depth - projected[ids, 2]
    valid = np.isfinite(depth) & (depth > 0)
    return dict(matched=int(np.sum(valid & (abs(error) <= tolerance))),
                cleared=int(np.sum(valid & (error > tolerance))))


def transform(points, source, destination):
    """Map world points rigidly with an arbitrary frame between two poses."""
    p = np.asarray(points, dtype=float)
    if p.ndim < 1 or p.shape[-1] != 3:
        raise ValueError('expected points with final dimension 3')
    a, qa = source
    b, qb = destination
    if np.shape(a) != (3,) or np.shape(b) != (3,) or not np.isfinite([a, b]).all():
        raise ValueError('expected finite translations')
    return ((p-a) @ matrix(qa)) @ matrix(qb).T + b


def support(points, frame, tolerance=.003):
    """Count distinct visible rays supporting or contradicting proposed points."""
    p = np.asarray(points, dtype=float)
    if p.ndim != 2 or p.shape[1] != 3 or not 0 < tolerance:
        raise ValueError('expected Nx3 world points and positive depth tolerance')
    return _support(p[np.isfinite(p).all(axis=1)], frame, tolerance)


def preview(geometry, state, left=None, right=None, obstacles=None, margin=.003):
    """Evaluate caller-selected poses together. No object model or action order."""
    if left is None and right is None:
        raise ValueError('supply at least one proposed pose')
    if not np.isfinite(margin) or margin < 0:
        raise ValueError('expected a nonnegative margin in metres')
    balls, reachable, surface = {}, {}, {}
    for arm, pose in (('left',left),('right',right)):
        if pose is None:
            pose = measured(state,arm)
        else:
            xyz, quat = pose
            if quat is None:
                quat = measured(state,arm)[1]
            pose = xyz, quat
            reachable[arm] = Reach(state,arm).check(*pose) is not None
        balls[arm] = world(hand(geometry,arm,state['opening'][arm]),pose)
        if obstacles is not None and arm in reachable:
            cloud = Surface(obstacles, np.asarray(pose[0]))
            surface[arm] = cloud.distance(balls[arm],margin)
    gap = min(separation(balls['left'],balls['right']),
              separation(balls['right'],balls['left']))
    passed = (all(reachable.values()) and gap >= margin
              and all(d >= margin for d in surface.values()))
    return dict(passed=passed, reachable=reachable, hand_gap_m=gap,
                observed_gap_m=surface)


def bind_general(robo, geometry):
    robo.axes = matrix
    robo.orient = orient
    robo.reach = lambda arm: Reach(robo.state(),arm)
    robo.route = lambda arm, poses: route(robo.reach(arm),poses)
    robo.transform = transform
    robo.support = support
    robo.preview = lambda *a, **kw: preview(geometry,robo.state(),*a,**kw)
