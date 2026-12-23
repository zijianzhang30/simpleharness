"""Joint endpoint previews for presenting a shaft to the opposite gripper."""
import numpy as np
if __package__:
    from .r5_contact import Reach, matrix, orient, quaternion, rotation, unit
else:
    from r5_contact import Reach, matrix, orient, quaternion, rotation, unit


def plans(state, grip_xyz, grip_quat, nut_xyz, axis, closing, turn_deg=15., pre=.055,
          inset=.010, rise=0., limit=6):
    """Screen a right-hand presentation and the full left pregrasp/contact/turn.

    The user supplies the expected world pose of the nut at presentation and a
    jaw direction normal to a flat. A positive turn uses the outward shaft axis.
    No physics or collision-free path guarantee. Nothing moves during a preview.
    """
    if not 0 < inset < pre or limit < 1 or not np.isfinite([pre,inset,rise,turn_deg]).all():
        raise ValueError('invalid approach or turn')
    right, left = Reach(state,'right'), Reach(state,'left')
    holder = right.check(grip_xyz,grip_quat)
    if holder is None:
        return []
    n,axis=np.asarray(nut_xyz,dtype=float),unit(axis)
    base=matrix(orient(-axis,closing))
    turns=rotation(axis,np.deg2rad(turn_deg))
    results=[]
    for roll in (0.,60.,-60.,120.,-120.,180.):
        axes=rotation(axis,np.deg2rad(roll))@base
        q=quaternion(axes)
        poses=[(n+pre*axis,q),(n+inset*axis,q),
               (n+(inset+rise)*axis,quaternion(turns@axes))]
        joints=[left.check(*goal) for goal in poses]
        if any(j is None for j in joints):
            continue
        # Avoid switching IK branches at the workpiece.
        delta=np.diff(np.asarray(joints),axis=0)
        if abs(delta).max()>1.25:
            continue
        margin=2.5-np.max(np.abs([holder,*joints]))
        cost=(np.linalg.norm(holder-right.joints)+np.linalg.norm(joints[0]-left.joints)
              +np.linalg.norm(delta)+.12/(.05+margin))
        results.append(dict(right=(np.array(grip_xyz),np.array(grip_quat)),pre=poses[0],
                            contact=poses[1],turn=poses[2],margin=float(margin),
                            cost=float(cost),roll=roll))
    return sorted(results,key=lambda p:p['cost'])[:limit]


def reanchor(plan, measured_right):
    """Apply measured-vs-planned pose residual under a rigid-grasp assumption."""
    target,quat=plan['right']
    rot=matrix(measured_right['quat_wxyz'])@matrix(quat).T
    origin=np.array(measured_right['xyz'])
    return {name:(origin+rot@(plan[name][0]-target),quaternion(rot@matrix(plan[name][1])))
            for name in ('pre','contact','turn')}

def bind_precision(robo):
    def present(grip_xyz, grip_quat, nut_xyz, axis, closing, **kwargs):
        """Transform an observed rigid grasp to a proposed presentation."""
        state=robo.state()
        now=state['tcp']['right']
        dr=matrix(grip_quat)@matrix(now['quat_wxyz']).T
        center=np.asarray(grip_xyz)+dr@(np.asarray(nut_xyz)-now['xyz'])
        return plans(state,grip_xyz,grip_quat,center,dr@axis,dr@closing,**kwargs)
    robo.present=present
    robo.presentations=lambda *a,**kw: presentations(robo.state(),*a,**kw)
    robo.reanchor=lambda plan: reanchor(plan,robo.state()['tcp']['right'])


def relative_error(target, measured):
    """Feedback for one TCP, after reanchoring the target on the holding hand."""
    p,q=target
    dr=matrix(q)@matrix(measured['quat_wxyz']).T
    angle=np.arccos(np.clip((np.trace(dr)-1)/2,-1.,1.))
    return np.asarray(p)-measured['xyz'],dr,float(angle)


def correct_free_space(target, measured):
    """One bounded bias correction for a measured, stationary free-space TCP.

    Never call with a loaded or contacting hand. Return None inside a dead band.
    """
    delta,dr,angle=relative_error(target,measured)
    dist=np.linalg.norm(delta)
    if not np.isfinite(dist) or dist>.005 or angle>np.deg2rad(1.):
        raise ValueError('replan instead of compensating a large residual')
    if dist<.00075 and angle<np.deg2rad(.2):
        return None
    return np.asarray(target[0])+delta,quaternion(dr@matrix(target[1]))


def presentations(state, nut_xyz, axis, closing, turn_deg=15., rise=0., limit=5):
    """Search for opposing wrist approaches while preserving the observed grasp.

    All geometry is relative to measured bases and the current shaft. Sample
    upright and inclined axis directions, then vary roll about the shaft.
    """
    right, left = Reach(state,'right'), Reach(state,'left')
    middle = (right.base+left.base)/2
    offset = np.asarray(nut_xyz,dtype=float)-right.pos
    if not .025 < np.linalg.norm(offset) < .3:
        raise ValueError('check measured object offset from the right TCP')
    span = unit(left.base-right.base)
    up = np.array([0.,0.,1.])
    back = unit(np.cross(up,span))
    original = matrix(orient(axis,closing))
    results=[]
    for yaw,pitch in [(30,0),(30,15),(20,15),(40,30),(10,0)]:
        along = rotation(up,np.deg2rad(yaw))@span
        outward = rotation(np.cross(along,up),np.deg2rad(pitch))@along
        lateral = unit(np.cross(up,outward))
        # Prefer a splayed holding wrist, keeping space for the turning wrist.
        desired = unit(.6*span-.7*back-.55*up)
        for roll in range(-180,180,30):
            dr=rotation(outward,np.deg2rad(roll))@matrix(orient(outward,lateral))@original.T
            wrist=dr@right.r
            if wrist[2,0] > .05 or wrist[:,0]@desired<.45:
                continue
            for depth,height in [(.45,.14),(.40,.16),(.35,.18)]:
                center=middle-.04*span-depth*back+height*up
                grip=center-.5*(dr@offset)
                tip=grip+dr@offset
                if min(tip[2],grip[2])-middle[2]<.09:
                    continue
                options=plans(state,grip,quaternion(wrist),tip,outward,dr@closing,
                              turn_deg=turn_deg,rise=rise,limit=1)
                if not options:
                    continue
                plan=options[0]
                plan.update(axis=outward,nut=tip)
                plan['cost']+=5*(1-wrist[:,0]@desired)+6*(.45-depth)
                results.append(plan)
    selected=[]
    for plan in sorted(results,key=lambda p:p['cost']):
        if len(selected)>=limit:
            break
        if all(np.linalg.norm(plan['pre'][0]-p['pre'][0])>.015 for p in selected):
            selected.append(plan)
    return selected
