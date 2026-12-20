"""Select a well-supported circular section before fitting a cylindrical grip."""
import numpy as np

if __package__:
    from .r5_contact import unit
else:
    from r5_contact import unit


def inliers(points, axis, tolerance=.0004):
    """Use deterministic three-point circle hypotheses to reject background.

    The tolerance assumes simulated depths. The downstream robust fit still
    estimates the radius, centre, axial extent and residual on the inliers.
    """
    p = np.asarray(points, dtype=float)
    if p.ndim != 2 or p.shape[1] != 3 or not 0 < tolerance < .01:
        raise ValueError('expected an Nx3 patch and positive radial tolerance')
    p = p[np.isfinite(p).all(axis=1)]
    if len(p) < 30:
        raise ValueError('need at least 30 visible returns')
    a = unit(axis)
    u = unit(np.cross(np.eye(3)[np.argmin(abs(a))],a))
    uv = (p-p.mean(0)) @ np.stack([u,np.cross(a,u)],axis=1)
    rng = np.random.default_rng(0)
    triples = uv[rng.integers(0,len(p),size=(256,3))]
    matrix = 2*(triples[:,1:]-triples[:,:1])
    usable = abs(np.linalg.det(matrix)) > 1e-7
    if not usable.any():
        raise ValueError('not enough visible curvature to fit a circle')
    q = np.sum(triples[usable]**2,axis=2)
    c = (np.linalg.inv(matrix[usable])@(q[:,1:]-q[:,:1])[...,None])[...,0]
    radii = np.linalg.norm(c-triples[usable,0],axis=1)
    valid = (radii>=.001)&(radii<=.034)
    if not valid.any():
        raise ValueError('no circular section in gripper range')
    c,radii = c[valid],radii[valid]
    sample = uv if len(uv)<=2048 else uv[rng.choice(len(uv),2048,replace=False)]
    distances = np.linalg.norm(sample[None,:,:]-c[:,None,:],axis=-1)
    votes = (abs(distances-radii[:,None])<tolerance).sum(axis=1)
    i = votes.argmax()
    mask = abs(np.linalg.norm(uv-c[i],axis=1)-radii[i])<tolerance
    if mask.sum()<max(30,.55*len(p)):
        raise ValueError('select a bare patch with one dominant cylinder')
    # Arc coverage matters even when the residual is small. A nearly flat
    # strip can support many different radii.
    x,y = (uv[mask]-c[i]).T
    angles = np.arctan2(y,x)
    mean = np.angle(np.mean(np.exp(1j*angles)))
    lo,hi = np.quantile(np.angle(np.exp(1j*(angles-mean))),[.05,.95])
    if hi-lo < np.deg2rad(40):
        raise ValueError('narrow arc, select a wider visible surface')
    return p[mask]
