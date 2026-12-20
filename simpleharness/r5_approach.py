"""Sample pinch directions with a shared jaw axis and visible obstacle checks."""
import numpy as np
if __package__:
    from .r5_motion import Surface
    from .r5_contact import Reach, matrix, quaternion, rotation, unit, orient
    from .r5_clearance import hand, measured, separation, world
    from .r5_route import route
else:
    from r5_motion import Surface
    from r5_contact import Reach, matrix, quaternion, rotation, unit, orient
    from r5_clearance import hand, measured, separation, world
    from r5_route import route


def approaches(geometry, state, arm, center, axis, closing, obstacles,
               deg=15., rise=0., clearance=.03, recess=.010, symmetry=2, limit=6):
    """Keep a common object centre while rolling and tilting both jaw surfaces."""
    p = np.asarray(center,dtype=float)
    if (p.shape!=(3,) or not np.isfinite([*p,deg,rise,clearance,recess]).all()
            or not 0<recess<.018 or not 0<clearance<=.10
            or not isinstance(symmetry,int) or not 1<=symmetry<=12
            or not isinstance(limit,int) or limit<1):
        raise ValueError('invalid geometry, clearance, symmetry or limit')
    a = unit(axis)
    axes = matrix(orient(-a,closing))
    scene = Surface(obstacles,p)
    reach = Reach(state,arm)
    other = 'right' if arm=='left' else 'left'
    moving = hand(geometry,arm,state['opening'][arm])
    fixed = world(hand(geometry,other,state['opening'][other]),measured(state,other))
    turn = rotation(a,np.deg2rad(deg))
    options = []
    for k in range(symmetry):
        roll=360.*k/symmetry
        basis=rotation(a,np.deg2rad(roll))@axes
        for tilt in (0,30,-30,55,-55,70,-70,85,-85):
            r=rotation(basis[:,1],np.deg2rad(tilt))@basis
            if r[2,0]>.25:
                continue
            q=quaternion(r)
            offset=-recess*r[:,0]
            poses=[(p+offset-clearance*r[:,0],q),(p+offset,q),
                   (p+rise*a+turn@offset,quaternion(turn@r))]
            preview=route(reach,poses)
            if not preview['feasible'] or max(preview['legs'][1:])>1.25:
                continue
            gaps=[]
            for i in (1,0,2):
                balls=world(moving,poses[i])
                gap=separation(balls,fixed)
                if gap<.003 or scene.distance(balls)<.003:
                    break
                gaps.append(gap)
            else:
                options.append(dict(pre=poses[0],contact=poses[1],turn=poses[2],
                                    roll=roll,tilt=tilt,clearance_m=min(gaps),**preview))
    return sorted(options,key=lambda c:c['travel']+.06/(.04+c['margin']))[:limit]
