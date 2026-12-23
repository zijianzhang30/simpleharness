"""Reachability of selected locations and paired endpoint hypotheses."""
import numpy as np

if __package__:
    from .r5_kinematics import Reach, orient
else:
    from r5_kinematics import Reach, orient


GUIDE = """
shared_workspace samples where EACH arm separately has IK for a downward
grasp. x_intervals are sampled runs at the stated world y,z. No interpolation
or simultaneous collision guarantee. robo.shared(points,left_q=None,right_q=None)
returns a boolean Nx2 array (left,right) of IK at world points. Defaults
to each wrist's current orientation. Compare candidate contact pairs BEFORE
committing a hand. m=robo.matches(left,right,first=None,shift=(0,0,0),
openings=None,limit=8) takes two LISTS of poses. With first='left' or 'right'
check the first contact against the parked hand, then translate BOTH targets
by shift (world metres). Optional openings maps arms to normalized future
openings. m.left_counts, m.right_counts count viable partners by input index.
m.options entries have .i and .j input indices, shifted .left and .right poses,
.gap_m (capped at .020). Endpoint IK and hand geometry only.
p=robo.pair() snapshots p.left,p.right. p.check(left=None,right=None) previews
one or both endpoints with .passed, .reachable, .hand_gap_m. p.relative()
gives left in right coordinates. p.arc(center,axis,deg,shift=(0,0,0),spin=True)
applies a common world rotation and translation to both poses. spin=False
keeps wrist orientations. robo.dual(left=None,right=None) sends one move
or a native sync for two targets. All moves check endpoint IK and 3 mm hand
clearance. precheck_failed means no dispatch, see t.precheck['reasons'].
t.pair_error reports relative TCP errors in m and deg after dispatch.
"""


def shared(state,points,left_q=None,right_q=None):
    xyz = np.asarray(points,dtype=float)
    if xyz.ndim!=2 or xyz.shape[1]!=3 or not np.isfinite(xyz).all():
        raise ValueError('expected finite Nx3 world points')
    masks = []
    for arm,q in zip(('left','right'),(left_q,right_q)):
        r = Reach(state,arm)
        masks.append([r.check(p,q) is not None for p in xyz])
    return np.asarray(masks,dtype=bool).T


def shared_summary(state):
    # The R5 bases are on the world X axis and face -Y. Do not use scene data.
    left,right = [Reach(state,a) for a in ('left','right')]
    center = ((left.base+right.base)/2).round(4)
    xs = np.round(center[0]+np.arange(-5,6)*.05,4)
    yz = [(round(float(center[1]-y),4),round(float(center[2]+z),4))
          for z in (.05,.15) for y in (.2,.35,.5)]
    points = [[x,y,z] for y,z in yz for x in xs]
    q = orient([0,0,-1],[0,1,0])
    mask = shared(state,points,q,q).all(axis=1).reshape(len(yz),len(xs))
    rows = []
    for (y,z),valid in zip(yz,mask):
        changes = np.flatnonzero(np.diff(np.r_[False,valid,False]))
        runs = [[float(xs[i]),float(xs[j-1])] for i,j in changes.reshape(-1,2)]
        rows.append(dict(y=y,z=z,x_intervals=runs))
    return dict(wxyz=q.round(7).tolist(),x_step_m=.05,rows=rows)


def bind_workspace(robo):
    def check(points,left_q=None,right_q=None):
        return shared(robo.state(),points,left_q,right_q)
    robo.shared = check
