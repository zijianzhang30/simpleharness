"""Estimate a cylindrical grip from the caller's selected visible surface."""
import numpy as np
if __package__:
    from .r5_contact import Reach, matrix, orient, unit
else:
    from r5_contact import Reach, matrix, orient, unit


def cylinder(points, axis):
    """Fit a circular cross section with a known direction and a robust loss."""
    p=np.asarray(points,dtype=float)
    if p.ndim!=2 or p.shape[1]!=3:
        raise ValueError('select an Nx3 patch of bare shaft')
    p=p[np.isfinite(p).all(axis=1)]
    if len(p)<30:
        raise ValueError('need at least 30 valid returns')
    axis=unit(axis)
    u=unit(np.cross(axis,np.eye(3)[np.argmin(np.abs(axis))]))
    basis=np.column_stack([u,np.cross(axis,u)])
    center=np.median(p,axis=0)
    plane=(p-center)@basis
    lo,hi=np.quantile((p-center)@axis,[.05,.95])
    if hi-lo<.008:
        raise ValueError('need a longer grip region')
    a=np.c_[2*plane,np.ones(len(p))]
    b=np.sum(plane**2,axis=1)
    w=np.ones(len(p))
    for _ in range(8):
        solution,_,rank,_=np.linalg.lstsq(a*w[:,None],b*w,rcond=None)
        if rank<3:
            raise ValueError('degenerate cylinder')
        c=solution[:2]
        radius=np.sqrt(max(0.,solution[2]+c@c))
        residual=np.abs(np.linalg.norm(plane-c,axis=1)-radius)
        w=1/(1+(residual/.0008)**2)
    if not .001<=radius<=.034 or np.median(residual)>.001:
        raise ValueError('inconsistent surface or diameter outside R5 range')
    center=center+basis@c+axis*((lo+hi)/2)
    return center,float(radius),float(np.median(residual))


def shaft_grasps(state, points, axis, arm='right'):
    """Preview open-hand pregrasp, pinch and a short vertical lift."""
    a=unit(axis)
    center,radius,err=cylinder(points,a)
    down=np.array([0.,0.,-1.])
    if abs(a@down)>.5:
        raise ValueError('expected a near-horizontal shaft')
    across=unit(np.cross(a,down))
    reach=Reach(state,arm)
    choices=[]
    for slope in (.21,.35,0.,-.2):
        q=orient(down+slope*a,across)
        x=matrix(q)[:,0]
        # Place the shaft inside the distal gripping region, allowing for the
        # measured tracking bias of the simulated fingers during descent.
        for recess in (.013,.017):
            pinch=center-recess*x
            targets=[(pinch-.045*x,q),(pinch,q),(pinch-.040*down,q)]
            if all(reach.check(*target) is not None for target in targets):
                choices.append(dict(zip(('above','pinch','lift'),targets)))
    return dict(center=center,radius=radius,error=err,options=choices)
