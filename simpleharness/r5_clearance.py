"""Local inter-hand clearance from measured TCPs, jaw gaps and fixed R5a geometry."""
import numpy as np
if __package__:
    from .r5_motion import hand, measured, separation, world
    from .r5_contact import matrix, quaternion, unit, Reach
    from .r5_route import axial
    from .r5_shaft import shaft_grasps
    from .r5_bimanual import presentations
else:
    from r5_motion import hand, measured, separation, world
    from r5_contact import matrix, quaternion, unit, Reach
    from r5_route import axial
    from r5_shaft import shaft_grasps
    from r5_bimanual import presentations


def clear_grasps(geometry, state, points, axis, arm='right'):
    """Exchange finger order to keep the designated end clear for a second hand."""
    result = shaft_grasps(state, points, axis, arm)
    reach = Reach(state,arm)
    body = hand(geometry,arm,state['opening'][arm])
    extent = len(geometry['left' if arm=='right' else 'right'])
    candidates = []
    for option in result['options']:
        for flip in (1,-1):
            r = matrix(option['pinch'][1]) @ np.diag([1,flip,flip])
            q = quaternion(r)
            poses = {k:(pos,q) for k,(pos,_) in option.items()}
            if not all(reach.check(*pose) is not None for pose in poses.values()):
                continue
            mount = world(body[:extent],poses['pinch'])
            extent_m = np.max((mount[:,:3]-result['center']) @ unit(axis) + mount[:,3])
            candidates.append((float(extent_m),poses))
    # Preserve preferred pinch depth and approach among unobstructed options.
    candidates.sort(key=lambda x:max(0.,x[0]-.020))
    result['options'] = [x[1] for x in candidates]
    result['mount_extent_m'] = [x[0] for x in candidates]
    return result


def screen(geometry, state, arm, options, paired=False):
    other = 'left' if arm=='right' else 'right'
    moving = hand(geometry,arm,state['opening'][arm])
    holder = hand(geometry,other,state['opening'][other])
    valid = []
    for p in options:
        fixed = world(holder,p['right'] if paired else measured(state,other))
        gaps = [separation(world(moving,p[k]),fixed) for k in ('contact','pre','turn')]
        if min(gaps) >= .003:
            valid.append(dict(p, clearance_m=min(gaps)))
    return valid


def bind_clearance(robo, geometry):
    def gap(arm,xyz,quat):
        s = robo.state()
        other = 'left' if arm=='right' else 'right'
        fixed = world(hand(geometry,other,s['opening'][other]),measured(s,other))
        return separation(world(hand(geometry,arm,s['opening'][arm]),(xyz,quat)),fixed)
    def options(arm,*args,**kw):
        s = robo.state()
        return screen(geometry,s,arm,axial(Reach(s,arm),*args,**kw))
    def paired(center,axis,closing,turn_deg=15.,rise=0.,limit=5):
        s = robo.state()
        plans = presentations(s,center,axis,closing,turn_deg,rise,limit=24)
        return screen(geometry,s,'left',plans,paired=True)[:limit]
    robo.clearance = gap
    robo.shaft_grasps = lambda *a,**kw: clear_grasps(geometry,robo.state(),*a,**kw)
    robo.axial = options
    robo.presentations = paired
