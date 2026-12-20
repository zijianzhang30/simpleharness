"""Sample joint-interpolated R5 paths from public state, independently of cuRobo."""
import numpy as np

if __package__:
    from .r5_dual import Pair, _pose
    from .r5_kinematics import Reach, matrix, solutions
    from .r5_links import Chain
    from .r5_motion import hand
else:
    from r5_dual import Pair, _pose
    from r5_kinematics import Reach, matrix, solutions
    from r5_links import Chain
    from r5_motion import hand


GUIDE = """
robo.sweep(left=None,right=None) previews motion from current state to one
or both poses, using joint interpolation. robo.object_path(center,axis,deg,
shift=(0,0,0),steps=None,spin=True) plans a shared arc about a world axis
then a proportional world shift. spin=False keeps wrist orientations.
It tries 1,2,4,8 subdivisions until clear unless steps is given. It returns
a dict with waypoints (left,right) and the same checks as sweep. With spin
it checks left-in-right drift from the initial grasp throughout the route.
Check 'clear' and 'warnings' before using the first waypoint. Both previews
are read-only. Use short segments, check actual contact and replan each time.
These sample inter-arm and non-neighbour self gaps in m (capped at 0.05)
and TCP spacing excursions (spacing_extra_m outside the commanded range).
They cannot see native routes, obstacles, payloads or slip. A warning applies
to the sampled route only. For dispatched moves t.precheck['path'] includes
the automatic preview, t.feedback gives warnings and t.grip monitors jaw
opening changes after closure. Re-observe before relying on a hold when
the gap changes. Compare independent point clouds with robo.regions(groups,
previous=None), where groups maps names to newly selected Nx3 world points.
Read .delta and .dyaw_deg per name. Perpendicular edges repeat every 90
degrees. Changes over 45 degrees and occlusion can invalidate the estimate.
"""

ARMS = ('left','right')


def _part(balls, frame):
    p,r = frame
    points = balls[:,:3] @ r.T + p
    radii = balls[:,3]
    return points,radii,(points-radii[:,None]).min(0),(points+radii[:,None]).max(0)


def _minimum(a,b,best):
    for i,(x,rx,lo,hi) in enumerate(a):
        for j,(y,ry,lo2,hi2) in enumerate(b):
            # Neighbouring link covers can intentionally overlap.
            if a is b and j-i<=2:
                continue
            if max((lo-hi2).max(),(lo2-hi).max()) >= max(0.,best[0]):
                continue
            dx = x[:,None,:]-y
            gaps = np.sqrt(np.einsum('ijk,ijk->ij',dx,dx))-rx[:,None]-ry
            dist = float(gaps.min())
            if dist<best[0]:
                best = dist,(i,j)
    return best


class Sweep:
    def __init__(self,body,geometry,state):
        self.chain = Chain(body)
        self.reach = [Reach(state,arm) for arm in ARMS]
        fixed = [np.asarray(v) for v in body['spheres']]
        self.groups = [fixed+[hand(geometry,a,state['opening'][a])] for a in ARMS]

    def shape(self,i,q):
        frames = self.chain.frames(self.reach[i],q)
        # The final group includes the wrist, palm and jaws in TCP coordinates.
        return [_part(v,f) for v,f in zip(self.groups[i],frames[:6]+frames[-1:])],frames[-1]

    def joints(self,i,target,previous):
        if target is None:
            return previous
        r = self.reach[i]
        p,q = target
        options = solutions(r.base_r.T@(p-r.base),r.base_r.T@matrix(q))
        return min(options,key=lambda v:np.linalg.norm(v-previous),default=None)

    def preview(self,waypoints,rigid=False):
        start = np.array([r.joints for r in self.reach])
        q0 = start
        route = []
        bounds = [float(np.linalg.norm(self.reach[0].pos-self.reach[1].pos))]
        for n,poses in enumerate(waypoints):
            goals = [self.joints(i,target,q0[i]) for i,target in enumerate(poses)]
            failed = [a+'_ik' for a,q in zip(ARMS,goals) if q is None]
            if failed:
                return dict(clear=False,warnings=failed,failed_waypoint=n+1,samples=0)
            q1 = np.array(goals)
            steps = max(4,int(np.ceil(np.abs(q1-q0).max()/.05)))
            route.extend(np.linspace(q0,q1,steps+1)[int(n>0):])
            xyz = [self.reach[i].pos if pose is None else pose[0] for i,pose in enumerate(poses)]
            bounds.append(float(np.linalg.norm(xyz[0]-xyz[1])))
            q0 = q1
        return self.measure(route,bounds,rigid)

    def measure(self,route,bounds,rigid=False):
        cross = (.05,None)
        own = [(.05,None),(.05,None)]
        distances = []
        peak_m = peak_deg = 0.
        reference = None
        for q in route:
            (left,(x,u)),(right,(y,v)) = [self.shape(i,v) for i,v in enumerate(q)]
            if rigid:
                pos,rot = v.T@(x-y), v.T@u
                if reference is None:
                    reference = pos,rot
                cosine = (np.trace(reference[1].T@rot)-1)/2
                peak_m = max(peak_m,float(np.linalg.norm(pos-reference[0])))
                peak_deg = max(peak_deg,float(np.rad2deg(np.arccos(np.clip(cosine,-1.,1.)))))
            cross = _minimum(left,right,cross)
            own[0] = _minimum(left,left,own[0])
            own[1] = _minimum(right,right,own[1])
            distances.append(float(np.linalg.norm(x-y)))
        extra = max(0.,min(bounds)-min(distances),max(distances)-max(bounds))
        warnings = []
        if cross[0]<.003:
            warnings.append('arms_close')
        warnings.extend(a+'_self' for a,(dist,_) in zip(ARMS,own) if dist<0)
        if extra>.005:
            warnings.append('spacing_excursion')
        if rigid and (peak_m>.005 or peak_deg>3):
            warnings.append('relative_drift')
        return dict(samples=len(distances), clear=not warnings, warnings=warnings,
                    rigid_peak=dict(m=round(peak_m,6),deg=round(peak_deg,4)) if rigid else None,
                    inter_m=round(cross[0],6), closest_links=cross[1],
                    self_m={a:round(v[0],6) for a,v in zip(ARMS,own)},
                    min_spacing_m=round(min(distances),6),max_spacing_m=round(max(distances),6),
                    spacing_extra_m=round(extra,6))


def preview_path(body,geometry,state,targets,op,args):
    poses = tuple(p if op=='sync' or arm==args[0] else None for arm,p in zip(ARMS,targets))
    return Sweep(body,geometry,state).preview([poses])


def feedback(value):
    notes = list(value.get('precheck',{}).get('path',{}).get('warnings',[]))
    for arm,entry in value.get('grip',{}).items():
        if entry['signal'] in ('gap_shrank','gap_grew','near_closed'):
            notes.append(arm+'_'+entry['signal']+'_verify_contact')
    if value['status']=='rejected':
        notes.append('revise_target_or_approach')
    elif not value['ok']:
        notes.append('recheck_measured_pose')
    return notes


def bind_sweep(robo,body,geometry):
    def sweep(left=None,right=None):
        if left is None and right is None:
            raise ValueError('supply at least one target')
        state = robo.state()
        pair = Pair(geometry,state)
        poses = [None if p is None else _pose(p,base)
                 for p,base in zip((left,right),(pair.left,pair.right))]
        return Sweep(body,geometry,state).preview([poses])

    def object_path(center,axis,deg,shift=(0,0,0),steps=None,spin=True):
        if steps is not None and (type(steps) is not int or not 1<=steps<=32):
            raise ValueError('expected 1 to 32 segments')
        state = robo.state()
        pair = Pair(geometry,state)
        plan = Sweep(body,geometry,state)
        for count in ((1,2,4,8) if steps is None else (steps,)):
            poses = [pair.arc(center,axis,t*deg,t*np.asarray(shift),spin)
                     for t in np.linspace(0.,1.,count+1)[1:]]
            result = plan.preview(poses,rigid=spin)
            if result['clear']:
                break
        return dict(result,waypoints=poses)

    robo.sweep = sweep
    robo.object_path = object_path
