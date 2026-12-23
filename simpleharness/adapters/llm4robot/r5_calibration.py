"""Fixed RGB-D camera registration to an R5 pair from empty finger sweeps.

The inputs contain aligned optical depth, intrinsics and robot measurements.
The simulator camera pose is deliberately absent. All distances are metres.
SciPy is required only for the offline mesh fit and verification.
"""
from dataclasses import dataclass, replace
from pathlib import Path
import json

import numpy as np

from simpleharness.perception.geometry import Camera
from .r5_contact import matrix
from simpleharness.perception.self_calibration import _rotation


@dataclass
class Sample:
    arm: str
    index: int
    split: str
    position: np.ndarray
    axes: np.ndarray
    opening: float
    points: np.ndarray


def samples(row, depths, k):
    """Retain only surfaces that move into view as the gripper toggles."""
    a,b = row['frames']
    if sorted((a['opening'],b['opening']))[0] > .06 or max(a['opening'],b['opening']) < .94:
        raise ValueError("expected an empty close and a fully open hand")
    pa,pb = [np.asarray(f['tcp']['xyz'],float) for f in (a,b)]
    ra,rb = [matrix(f['tcp']['quat_wxyz']) for f in (a,b)]
    if np.linalg.norm(pa-pb) > .002 or np.trace(ra.T@rb)<1+2*np.cos(np.deg2rad(1)):
        raise ValueError("hand moved during finger sweep")
    u,v = depths
    if u.shape != v.shape or u.ndim != 2:
        raise ValueError("depth size changed")
    result = []
    for f,d,other,pos,rot in [(a,u,v,pa,ra),(b,v,u,pb,rb)]:
        mask = np.isfinite(d) & np.isfinite(other) & (d > 0) & (other-d > .004)
        y,x = np.nonzero(mask)
        p = (np.c_[x+.5,y+.5,np.ones_like(x)] @ np.linalg.inv(k).T) * d[y,x,None]
        if len(p) < 50:
            raise ValueError("not enough visible finger motion")
        p = p[np.linalg.norm(p-np.median(p,axis=0),axis=1)<.115]
        if not 50 <= len(p) < .04*d.size:
            raise ValueError("ambiguous finger surface")
        result.append(Sample(row['arm'], row['index'],row['split'],pos,rot,f['opening'],p))
    return result


def read_sweep(root):
    root = Path(root)
    k = np.load(root/'intrinsics.npy')
    records = []
    issues = []
    shape = None
    for line in (root/'views.jsonl').read_text().splitlines():
        row = json.loads(line)
        try:
            if 'frames' not in row:
                raise ValueError('skipped motion')
            depths = [np.load(root/(f['name']+'.npy')) for f in row['frames']]
            if shape is not None and shape!=depths[0].shape:
                raise ValueError('inconsistent camera shape')
            shape=depths[0].shape
            records.extend(samples(row, depths, k))
        except ValueError as exc:
            issues.append([row['arm'],row['index'],str(exc)])
    if not records:
        raise ValueError("no usable finger sweeps")
    return k,shape,records,issues


def align(x, y):
    """Proper rigid transform from noisy paired 3-D landmarks."""
    a,b = x.mean(0),y.mean(0)
    u,s,vt = np.linalg.svd((x-a).T@(y-b))
    if s[1]<1e-4:
        raise ValueError('landmarks are collinear')
    r = vt.T@np.diag([1.,1.,np.linalg.det(vt.T@u.T)])@u.T
    return r,b-r@a


def finger_surface(meshes, link, count=42000):
    """Uniformly sample the R5a CAD surface including the distal finger recess."""
    path = Path(meshes)/f'link{link}.STL'
    faces = np.fromfile(path, dtype='3<f4,(3,3)<f4,<u2',offset=84)['f1'].astype(float)
    a,b,c = faces.transpose(1,0,2)
    n = np.cross(b-a,c-a)
    size = np.linalg.norm(n,axis=1)
    rng = np.random.default_rng(link)
    idx = rng.choice(len(a),count,p=size/size.sum())
    weights = rng.dirichlet([1.,1.,1.],count)
    pts = np.einsum('ni,nij->nj',weights,faces[idx])
    normal = n[idx]/size[idx,None]
    # link6 origin to TCP is 140 mm along X, finger joints are symmetric about Y=0.
    pts += [-.05343, .024896 if link==7 else -.0249, -.0002436]
    return pts,normal


class Fingers:
    def __init__(self, meshes):
        from scipy.spatial import cKDTree
        self.trees=[]
        for link in [7,8]:
            p,n=finger_surface(meshes,link)
            self.trees.append((cKDTree(p),n))

    def visible(self, camera, opening):
        """Approximate the exterior skin seen from the current camera origin."""
        from scipy.spatial import cKDTree
        view=object.__new__(Fingers)
        view.trees=[]
        for sign,(tree,normals) in zip((1,-1),self.trees):
            points = tree.data + [0,sign*.035*opening,0]
            facing = np.sum(normals*(camera-points),axis=1)>0
            # Angular depth buffer across both jaws. Keep the near surface.
            view.trees.append((points,tree.data,normals,facing))
        direction = -camera / np.linalg.norm(camera)
        u=np.cross(direction,np.eye(3)[np.argmin(np.abs(direction))])
        u/=np.linalg.norm(u)
        basis=np.stack([u,np.cross(direction,u),direction],axis=1)
        vectors=(np.vstack([a for a,_,_,_ in view.trees])-camera)@basis
        depth=vectors[:,2]
        if min(depth)<=0:
            raise ValueError("Invalid view direction")
        ij=np.floor(vectors[:,:2]/depth[:,None]*np.linalg.norm(camera)/.001).astype(int)
        key=(ij[:,0]-ij[:,0].min())*(np.ptp(ij[:,1])+1)+ij[:,1]-ij[:,1].min()
        nearest=np.full(key.max()+1,np.inf)
        np.minimum.at(nearest,key,depth)
        keep=depth<nearest[key]+.0015
        offset=0
        for j,(points,data,normals,facing) in enumerate(view.trees):
            mask=facing & keep[offset:offset+len(points)]
            if mask.sum()<20:
                raise ValueError("insufficient visible surface")
            view.trees[j]=(cKDTree(data[mask]),normals[mask])
            offset+=len(points)
        return view

    def match(self, local, opening):
        options=[]
        for sign,(tree,normals) in zip((1,-1),self.trees):
            offset = np.array([0,sign*.035*opening,0])
            dist,idx = tree.query(local-offset)
            options.append((dist,tree.data[idx]+offset,normals[idx]))
        best = (options[0][0] > options[1][0]).astype(int)
        return tuple(np.stack(cols)[best,np.arange(len(best))] for cols in zip(*options))


def residuals(model, view, r, t):
    world = view.points@r.T+t
    local = (world-view.position)@view.axes
    dist,goal,normals = model.match(local,view.opening)
    err = np.sum((local-goal)*normals,axis=1)
    return world,dist,err,normals@view.axes.T


def fit(model, training):
    if any(v.split!='fit' for v in training):
        raise ValueError('check views cannot enter the fit')
    for arm in ('left','right'):
        if len({v.index for v in training if v.arm==arm})<3:
            raise ValueError('need three training poses per arm')
    x = np.array([np.median(v.points,axis=0) for v in training])
    y = np.array([v.position - .018*v.axes[:,0] for v in training])
    r,t = align(x,y)
    origin = y.mean(0)
    training = [replace(v,points=v.points[::max(1,len(v.points)//650)]) for v in training]
    for scale in [.028,.012,.005,.002,.001]:
        if scale in (.028,.005):
            models=[model.visible((t-v.position)@v.axes,v.opening) for v in training]
        for _ in range(9):
            rows=[]
            for v,m in zip(training,models):
                world,dist,err,normals = residuals(m,v,r,t)
                w=1/(1+(dist/scale)**2)/np.sqrt(len(dist))
                j=np.c_[np.cross(world-origin,normals),normals]
                rows.append(np.c_[j,-err]*w[:,None])
            m=np.vstack(rows)
            delta,_,rank,_=np.linalg.lstsq(m[:,:6],m[:,6],rcond=None)
            if rank!=6 or not np.isfinite(delta).all():
                raise ValueError('insufficient geometry for a rigid fit')
            dr=_rotation(delta[:3])
            r,t=dr@r,dr@(t-origin)+origin+delta[3:]
            if np.linalg.norm(delta)<1e-7:
                break
    transform=np.eye(4)
    transform[:3,:3]=r
    transform[:3,3]=t
    return transform


def calibrate(root, meshes):
    k,(h,w),records,issues=read_sweep(root)
    model=Fingers(meshes)
    training=[v for v in records if v.split=='fit']
    check=[v for v in records if v.split=='check']
    for arm in ('left','right'):
        if len({v.index for v in check if v.arm==arm})<2:
            raise ValueError('need two independent check poses per arm')
    if any(np.linalg.norm(a.position-b.position)<.005 for a in training for b in check):
        raise ValueError('fit and check poses overlap')
    pose=fit(model,training)
    cam=Camera(k,pose,w,h)
    stats=[]
    for v in records:
        _,d,e,_=residuals(model,v,pose[:3,:3],pose[:3,3])
        stats.append(dict(arm=v.arm,index=v.index,split=v.split,opening=v.opening,n=len(d),
                          surface_median_mm=float(np.median(d)*1000),
                          surface_p90_mm=float(np.quantile(d,.9)*1000),
                          within_2mm=float(np.mean(d<.002))))
    return cam,stats,issues


def quality(stats):
    """Per-view simulation development gate. Also reject the earlier biased fit."""
    checks=[v for v in stats if v['split']=='check']
    for arm in ('left','right'):
        group=[v for v in checks if v['arm']==arm]
        for open_hand in [True,False]:
            if len({v['index'] for v in group if (v['opening']>.5)==open_hand})<2:
                return False
    return all(v['surface_p90_mm']<=1. and v['within_2mm']>=.95 for v in checks)


def fitted_meta(path, shape):
    """Supply the fitted overview to R5 Cells in native (-Z forward) convention."""
    data=json.loads(Path(path).read_bytes())
    if (data['schema']!='r5-overview-v1' or data.get('accepted') is not True
            or not quality(data['stats']) or tuple(shape)!=(data['height'],data['width'])):
        raise ValueError('missing or unsuitable R5 calibration')
    cam=Camera(data['intrinsics'],data['camera_to_world'],data['width'],data['height'])
    # The camera model in the Cell accepts integer pixel centers. Fit used
    # corner-origin raster coordinates (u+.5,v+.5), so shift K accordingly.
    k=cam.intrinsics.copy()
    k[:2,2]-=.5
    return dict(intrinsic_matrix=k.tolist(),distortion=[0.]*5,
                extrinsic_matrix=(cam.camera_to_world@np.diag([1,-1,-1,1])).tolist())
