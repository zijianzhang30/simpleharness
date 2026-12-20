"""Preview opposed pushes around a rectangular footprint from measured R5 state."""
import numpy as np
if __package__:
    from .r5_contact import Reach, matrix, orient, rz
else:
    from r5_contact import Reach, matrix, orient, rz


def _arm_candidates(reach, start, end, normal, lift):
    """Screen all endpoints with one wrist rotation throughout a short push."""
    tangent=np.r_[-normal[1],normal[0],0.]
    outside=np.r_[normal,0.]
    shoulder=reach.base[:2]-start[:2]
    shoulder/=max(.01,np.linalg.norm(shoulder))
    # A straight-down option plus several ways to keep the wrists separated.
    tilts=([0.,0.],-.36*normal,-.55*shoulder,
           -.45*normal-.32*shoulder,-.7*shoulder,-.22*normal)
    options=[]
    choices=[(tilt,jaw) for tilt in tilts for jaw in (tangent,-tangent)]
    choices.append(([0.,-.75],[1.,0.,0.]))
    for tilt,jaw in choices:
        q=orient(np.r_[tilt,-1.],jaw)
        x=matrix(q)[:,0]
        # The control point is proximal to the tip. Keep the tip at the
        # requested height while varying tilt, including the outward gap.
        p=start-.0176*x
        final=end-.0176*x
        # Lower outside the object's footprint, then approach horizontally.
        outer=p+.018*outside
        points=np.array([outer+lift,outer,p,final,final+lift])
        joints=[reach.check(xyz,q) for xyz in points]
        if any(row is None for row in joints):
            continue
        jumps=np.diff(joints,axis=0)
        if abs(jumps).max()>1.35:
            continue
        joint_margin=2.5-abs(np.array(joints)).max()
        cost=(.65*np.linalg.norm(joints[0]-reach.joints)+np.linalg.norm(jumps)
              +.10/(joint_margin+.06)+.25*abs(x@outside))
        options.append((cost,points,q))
    return options


def push_options(state, center_xy, lengths, angle, tip_z, deg, shift=(0.,0.),
                 gap=.014, clearance=.06, limit=4):
    """Generate approach/descent/contact/end/exit pose pairs. Angles are degrees.

    First length is along angle. The sign of deg selects the direction of the
    force couple. Each phase contains native left and right (xyz,WXYZ) targets.
    No execution or access to native planning. Re-measure after every push.
    """
    center=np.asarray(center_xy,dtype=float)
    size=np.asarray(lengths,dtype=float)
    shift=np.asarray(shift,dtype=float)
    if (any(v.shape!=(2,) for v in (center,size,shift)) or
        not np.isfinite([*center,*size,*shift,angle,tip_z,deg,gap,clearance]).all()
        or min(size)<.04 or not 0<abs(deg)<=45 or gap<0 or clearance<=0 or limit<1):
        raise ValueError('need finite positive dimensions, clearance, and a 0-45 degree stroke')
    arms=[Reach(state,side) for side in ('left','right')]
    base=rz(np.deg2rad(angle))[:2,:2]
    rot=rz(np.deg2rad(deg))[:2,:2]
    lift=np.array([0.,0.,clearance])
    result=[]
    for edge in range(4):
        n=base[:,edge%2]*(1 if edge<2 else -1)
        t=np.array([-n[1],n[0]])*np.sign(deg)
        delta=n*(size[edge%2]/2+gap)+t*(size[1-edge%2]/2-.020)
        next_delta=rot@delta
        left_input=np.r_[center+delta,tip_z]
        right_input=np.r_[center-delta,tip_z]
        goals=[np.r_[center+shift+s*next_delta,tip_z] for s in (1,-1)]
        # Never ask the hands to swap sides in a push.
        if min(delta[0],next_delta[0])<.01:
            continue
        left=_arm_candidates(arms[0],left_input,goals[0],n,lift)
        right=_arm_candidates(arms[1],right_input,goals[1],-n,lift)
        for a,lp,lq in left:
            for b,rp,rq in right:
                # Check nominal wrist separation along linear strokes only.
                # The native planner still owns paths and collision checks.
                lw=lp-.14*matrix(lq)[:,0]
                rw=rp-.14*matrix(rq)[:,0]
                if min(lw[:,0]-rw[:,0])<.035:
                    continue
                offset=lw-rw
                velocity=np.diff(offset,axis=0)
                fraction=np.clip(-np.sum(velocity*offset[:-1],axis=1)/
                                 np.maximum(1e-12,np.sum(velocity*velocity,axis=1)),0.,1.)
                separation=np.linalg.norm(offset[:-1]+fraction[:,None]*velocity,axis=1).min()
                cost=a+b+.15/(.01+separation)
                phases={name:((lp[j],lq),(rp[j],rq))
                        for j,name in enumerate(('above','outside','start','end','exit'))}
                result.append(dict(edge=edge,cost=float(cost),separation=float(separation),**phases))
    selected=[]
    for p in sorted(result,key=lambda p:p['cost']):
        if len(selected)>=limit:
            break
        # Avoid returning the same wrist axes with just finger signs flipped.
        def distinct(old):
            if old['edge']!=p['edge']:
                return True
            return any(np.linalg.norm(a[0]-b[0])>.004 for a,b in zip(old['above'],p['above']))
        if all(distinct(o) for o in selected):
            selected.append(p)
    return selected
