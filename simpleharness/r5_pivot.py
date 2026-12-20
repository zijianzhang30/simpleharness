"""Estimate swing about a measured pinch axis from two public RGB-D views."""
import numpy as np

if __package__:
    from .r5_contact import matrix, ry
    from .r5_grip import _support
else:
    from r5_contact import matrix, ry
    from r5_grip import _support


def pivot(points, center, before, after, frame, arm='right', recess=.010,
          tolerance=.002, span=40):
    """Find depth support for a target attached to a swinging object.

    The caller selects the visible object patch and a feature in the BEFORE
    frame. The hypothesis rotates around the holder's closing line through
    the pinch. Scores are from depth rays, not jaw forces or success labels.
    """
    p = np.asarray(points, dtype=float)
    c = np.asarray(center, dtype=float)
    if (p.ndim != 2 or p.shape[1] != 3 or c.shape != (3,) or not np.isfinite(c).all()
            or not 0 <= recess <= .018 or not 0 < tolerance < .01
            or type(span) is not int or not 5 <= span <= 90):
        raise ValueError('expected an Nx3 patch, feature xyz and valid search limits')
    p = p[np.isfinite(p).all(axis=1)]
    if len(p) < 30 or before['step'] >= after['step'] or frame.step != after['step']:
        raise ValueError('need a visible patch and a fresh frame after motion')
    if arm not in ('left','right'):
        raise ValueError('invalid holder')
    start, end = (s['tcp'][arm] for s in (before,after))
    r0, r1 = (matrix(tcp['quat_wxyz']) for tcp in (start,end))
    offset = np.array([recess,0.,0.])
    base = start['xyz'] + r0 @ offset
    dest = end['xyz'] + r1 @ offset
    local = (p - base) @ r0
    target = (c - base) @ r0
    if np.linalg.norm(target[[0,2]]) < .01:
        raise ValueError('target too close to the closing axis')
    # Count each ray once. A nearer surface can conceal the moving feature.
    # Farther depths contradict the hypothesis. Reward actual matches.
    scores = []
    for angle in range(-span,span+1):
        r = r1 @ ry(np.deg2rad(angle))
        hits = _support(local @ r.T + dest,frame,tolerance)
        score = hits['matched'] - .5*hits['cleared']
        scores.append((score, angle, r, hits))
    best, angle, r, hits = max(scores,key=lambda t:(t[0],-abs(t[1])))
    other = max(t[0] for t in scores if abs(t[1]-angle)>=5)
    reliable = (abs(angle)<span and hits['matched'] >= max(20,.30*len(p))
                and best-other >= .1*len(p) and hits['cleared'] < hits['matched'])
    rigid = dest + r1 @ target
    return dict(visual='supported' if reliable else 'unknown',
                center=dest+r@target if reliable else None, rigid=rigid,
                rotation=r@r0.T if reliable else None, pivot_deg=angle if reliable else None,
                matched=hits['matched'],cleared=hits['cleared'],points=len(p),
                rigid_matched=scores[span][3]['matched'])


def watch(state, arm, center, frame, points=None, radius=.011, recess=.010):
    """Capture a patch once and return a read-only estimator for later frames."""
    before = state()
    c = np.array(center, dtype=float)
    if (arm not in ('left','right') or frame.step != before['step']
            or c.shape != (3,) or not np.isfinite(c).all()
            or not 0 < radius <= .05 or not 0 <= recess <= .018):
        raise ValueError('need current frame, holding arm, feature xyz and a valid radius and recess')
    if points is None:
        tcp = before['tcp'][arm]
        origin = tcp['xyz'] + recess * matrix(tcp['quat_wxyz'])[:,0]
        length = np.linalg.norm(c-origin)
        if length < .03:
            raise ValueError('for short objects select a visible patch manually')
        axis = (c-origin)/length
        p = frame.xyz().reshape(-1,3)
        u = p-origin
        s = u@axis
        use = (s>.023)&(s<length+.008)
        points = p[use][np.linalg.norm(u[use]-s[use,None]*axis,axis=1)<radius]
    patch = np.array(points,dtype=float)
    if (patch.ndim!=2 or patch.shape[1]!=3
            or np.isfinite(patch).all(axis=1).sum()<30):
        raise ValueError('need at least 30 visible points on the held object')

    def estimate(current):
        return pivot(patch,c,before,state(),current,arm,recess)
    return estimate
