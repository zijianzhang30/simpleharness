"""Candidate matching and planar measurements on caller-selected world points."""
import numpy as np

if __package__:
    from .r5_dual import Check, Pair, _pose, _xyz
    from .r5_kinematics import Reach
    from .r5_motion import hand, world, separation
else:
    from r5_dual import Check, Pair, _pose, _xyz
    from r5_kinematics import Reach
    from r5_motion import hand, world, separation


def _envelope(balls):
    radii = balls[:, 3:]
    return balls, balls[:, :3] - radii, balls[:, :3] + radii


def _gap(a, b, cap):
    # A separated axis rules out distances below cap in both directions.
    def near(first, second):
        balls, lo, hi = first
        mask = ((lo <= second[2].max(0)+cap) & (hi >= second[1].min(0)-cap)).all(1)
        return balls[mask]
    x = near(a, b)
    if not len(x):
        return cap
    y = near(b, a)
    if not len(y):
        return cap
    return min(cap, separation(x, y), separation(y, x))


def matches(pair, left, right, first=None, shift=(0,0,0), openings=None, margin=.003, limit=8):
    """Rank a Cartesian product of endpoint hypotheses. Nothing is dispatched."""
    if first not in (None, 'left', 'right'):
        raise ValueError('first must be left, right or None')
    if not np.isfinite(margin) or margin < 0 or not isinstance(limit, int) or limit < 1:
        raise ValueError('expected nonnegative clearance and positive integer limit')
    shift = _xyz(shift)
    if first is None and np.any(shift):
        raise ValueError('shift requires a first arm')
    state = pair._state
    widths = dict(state['opening'])
    for arm, value in (openings or {}).items():
        if arm not in ('left','right') or not 0 <= value <= 1:
            raise ValueError('expected normalized left or right opening')
        widths[arm] = value

    def candidates(arm, poses):
        reach = Reach(state, arm)
        balls = hand(pair._geometry, arm, widths[arm])
        out = []
        for index, raw in enumerate(poses):
            if raw is None:
                raise ValueError('expected a list of (xyz,quat) poses per arm')
            pose = _pose(raw, getattr(pair,arm))
            future = (pose[0]+shift,pose[1])
            q = reach.check(*future)
            if q is None or (pair.posture and not pair.posture.accepts(arm,*future)):
                continue
            if arm == first:
                if not pair.check(**{arm:pose}, margin=margin).passed:
                    continue
                rest = 'left' if arm=='right' else 'right'
                passive = world(hand(pair._geometry,rest,state['opening'][rest]),getattr(pair,rest))
                if _gap(_envelope(world(balls,future)),_envelope(passive),margin) < margin:
                    continue
            travel = float(np.linalg.norm(q-reach.joints))
            out.append((index, future, _envelope(world(balls,future)), travel))
        return out

    left, right = list(left), list(right)
    if len(left)*len(right)>16384:
        raise ValueError('split the candidate lists into batches of at most 16384 pairs')
    a,b = candidates('left',left),candidates('right',right)
    lc,rc = [0]*len(left), [0]*len(right)
    options = []
    cap = max(margin,.020)
    for i,lpose,lballs,lt in a:
        for j,rpose,rballs,rt in b:
            gap = _gap(lballs,rballs,cap)
            if gap >= margin:
                lc[i] += 1
                rc[j] += 1
                options.append(Check(i=i,j=j,left=lpose,right=rpose,gap_m=gap,travel=lt+rt))
    def rank(v):
        count = lc[v.i] if first=='left' else rc[v.j] if first=='right' else 0
        return -count, -v.gap_m, v.travel
    options.sort(key=rank)
    return Check(options=options[:limit], count=len(options), left_counts=lc, right_counts=rc,
                 eligible=(len(a),len(b)))


def _plane(points, previous):
    cloud = np.asarray(points,dtype=float)
    if cloud.ndim not in (2,3) or cloud.shape[-1]!=3:
        raise ValueError('each region must contain Nx3 or HxWx3 world points')
    cloud = cloud.reshape(-1,3)
    cloud = cloud[np.isfinite(cloud).all(1)]
    # Equalize density and bound the projection work for a full camera frame.
    xy = np.unique(np.floor(cloud[:,:2]/.002),axis=0)*.002+.001
    result = Check(n=len(xy), center=None, delta=None, yaw_deg=None, dyaw_deg=None,
                   edge_fraction=None)
    if len(xy)<32:
        return result
    xy = xy[::max(1,(len(xy)+4095)//4096)]
    # Look for two perpendicular families of supported outer edges. Only a
    # quarter turn is observable without point correspondences or texture.
    angles = np.arange(-45.,45.,.5)
    rad = np.deg2rad(angles)
    axes = np.array([np.cos(rad),np.sin(rad)])
    projected = np.concatenate((xy @ axes,xy @ np.vstack((-axes[1],axes[0]))),axis=1)
    lo,hi = np.percentile(projected,[.5,99.5],axis=0)
    distance = np.minimum(abs(projected-lo),abs(projected-hi))
    support = np.maximum(0,1-distance/.003).mean(0).reshape(2,-1).sum(0)
    best = int(np.argmax(support))
    center = (lo+hi).reshape(2,-1)[:,best]/2
    u,v = axes[:,best]
    x,y = np.array([[u,-v],[v,u]]) @ center
    result['center'] = np.array([x,y,np.median(cloud[:,2])])
    result['edge_fraction'] = float(support[best])
    if previous and previous['center'] is not None:
        result['delta'] = result.center-previous['center']
    spread = (hi-lo).reshape(2,-1)[:,best]
    if spread.min()<.008 or support[best] < 1.3*np.median(support):
        return result
    result['yaw_deg'] = float(angles[best])
    if previous and previous['yaw_deg'] is not None:
        result['dyaw_deg'] = (result.yaw_deg-previous['yaw_deg']+45)%90-45
        result['yaw_deg'] = previous['yaw_deg']+result.dyaw_deg
    return result


def regions(groups, previous=None):
    """Estimate apparent planar pose and changes for each named visible region."""
    return {name:_plane(points,(previous or {}).get(name)) for name,points in groups.items()}


def bind_coord(robo, geometry):
    def match(left, right, *args, **kw):
        result = matches(Pair(geometry,robo.state()),left,right,*args,**kw)
        # Preserve the native scored options and expose the common indexed view.
        result['candidates'] = [dict(i=o.i, j=o.j, left=o.i, right=o.j,
                                     poses=dict(left=o.left, right=o.right))
                                for o in result.options]
        return result
    robo.matches = match
    robo.regions = regions
