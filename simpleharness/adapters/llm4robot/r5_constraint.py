"""Optional world-axis constraints for single-arm moves, using measured R5 state."""
from types import SimpleNamespace
import numpy as np

if __package__:
    from .r5_kinematics import Reach, forward, matrix, solutions, unit
    from .r5_dual import prepare
else:
    from r5_kinematics import Reach, forward, matrix, solutions, unit
    from r5_dual import prepare


GUIDE = """
Plain move targets only the endpoint. When turning around a known world line
while maintaining contact, use c=dict(pivot=center,axis=direction,tolerance=.002)
in metres. p,q=robo.reach(arm).arc(center,direction,deg,rise) includes signed
axial travel in metres. robo.review_move(arm,p,q,constraint=c) returns a dict
without moving. t=robo.move(arm,p,q,constraint=c) uses the fewest tested
segments meeting estimated radial tolerance. Supply a consistent target under
180 degrees. Each segment costs one native decision. t.constraint describes
progress. Check t.ok and reobserve after partial motion. Estimates assume
linear joints and rigid grasp. They cannot guarantee contact or actual path.
"""


def hint(state):
    if all(.03 < v < .45 for v in state['opening'].values()):
        return ('Both jaws partly closed. Verify contact visually. For a loaded turn, '
                'review_move with pivot and axis before choosing a constrained move.')


def _point(x):
    p = np.asarray(x, dtype=float)
    if p.shape != (3,) or not np.isfinite(p).all():
        raise ValueError('expected finite world XYZ')
    return p


class Turn:
    def __init__(self, state, arm, xyz, quat, constraint):
        self.reach = reach = Reach(state, arm)
        if not isinstance(constraint, dict) or set(constraint) - {'pivot','axis','tolerance'}:
            raise ValueError('use pivot, axis and optional tolerance')
        self.tol = float(constraint.get('tolerance', .002))
        if not np.isfinite(self.tol) or self.tol <= 0:
            raise ValueError('expected positive finite tolerance')
        axis = self.axis = unit(constraint['axis'])
        pivot = _point(constraint['pivot'])
        # Use the point on the line nearest the TCP, independent of line origin.
        self.center = pivot + axis * ((reach.pos-pivot) @ axis)
        self.marker = reach.r.T @ (self.center-reach.pos)
        self.xyz, self.quat = _point(xyz), quat
        dr = matrix(quat) @ reach.r.T
        skew = [dr[2,1]-dr[1,2], dr[0,2]-dr[2,0], dr[1,0]-dr[0,1]]
        self.deg = np.rad2deg(np.arctan2(axis @ skew, np.trace(dr)-1))
        self.rise = (self.xyz-reach.pos) @ axis
        p, q = reach.arc(self.center, axis, self.deg, self.rise)
        if (not 1e-6 < abs(self.deg) < 179.999999 or
                np.linalg.norm(matrix(q)-matrix(quat)) > 1e-5 or
                np.linalg.norm(p-self.xyz) > 1e-5):
            raise ValueError('inconsistent axis, pivot or angle; recompute with reach.arc')

    def radial(self, p, r):
        v = p + r @ self.marker - self.center
        return float(np.linalg.norm(v - self.axis*(v @ self.axis)))

    def sample(self, count, geometry, state, arm):
        reach = self.reach
        last, peak, poses = reach.joints, 0., []
        for i in range(1,count+1):
            t = i/count
            p,q = ((self.xyz,self.quat) if i==count else
                   reach.arc(self.center,self.axis,t*self.deg,t*self.rise))
            _,check = prepare(geometry,state,'move',[arm,p,q],False)
            if not check['passed']:
                return [], None, ','.join(check['reasons'])
            choices = solutions(reach.base_r.T@(p-reach.base), reach.base_r.T@matrix(q))
            goal = min(choices, key=lambda a: np.linalg.norm(a-last))
            for joints in np.linspace(last,goal,max(17,int(np.max(abs(goal-last))/.025)+2)):
                x,r = forward(joints)
                peak = max(peak,self.radial(reach.base+reach.base_r@x,reach.base_r@r))
            poses.append((p,q))
            last = goal
        return poses, peak, None


def bind_constraint(robo, geometry, log):
    native = robo.move

    def plan(state,arm,xyz,quat,constraint):
        info = dict(passed=False,segments=0,completed=0)
        try:
            turn = Turn(state,arm,xyz,quat,constraint)
        except (KeyError,ValueError,TypeError) as exc:
            return None,[],dict(info,reason=str(exc))
        info.update(deg=float(turn.deg),tolerance_m=turn.tol)
        for n in (1,2,4,8,16):
            if state['decisions']+n > state.get('max_decisions', 60):
                return turn,[],dict(info,reason='decision_budget')
            poses,peak,reason = turn.sample(n,geometry,state,arm)
            if n==1:
                info['direct_peak_m'] = peak
            if reason:
                return turn,[],dict(info,reason=reason)
            info['estimated_peak_m'] = peak
            if peak <= turn.tol:
                return turn,poses,dict(info,passed=True,segments=n)
        return turn,[],dict(info,reason='radial_tolerance')

    def review(arm,xyz,quat,*,constraint):
        info = plan(robo.state(),arm,xyz,quat,constraint)[2]
        log(dict(op='review',arm=arm,**info))
        return info

    def move(arm,xyz,quat=None,*,constraint=None):
        if constraint is None:
            return native(arm,xyz,quat)
        start = robo.state()
        turn,poses,info = plan(start,arm,xyz,quat,constraint)
        log(dict(op='plan',arm=arm,**info))
        if not poses:
            return SimpleNamespace(ok=False,reached=False,status='precheck_failed',
                                   steps_used=0,message=info['reason'],constraint=info)
        total = 0
        for p,q in poses:
            t = native(arm,p,q)
            total += t.steps_used
            if not t.ok:
                info['reason'] = t.status
                break
            info['completed'] += 1
            state = robo.state()
            actual = Reach(state,arm)
            error = turn.radial(actual.pos,actual.r)
            info['observed_peak_m'] = max(info.get('observed_peak_m',0.),error)
            if error > turn.tol:
                info['reason'] = 'radial_deviation'
                break
            if any(.03 < v < .45 and state['opening'][a] <= .03
                   for a,v in start['opening'].items()):
                info['reason'] = 'jaw_closed'
                break
        log(dict(op='result',arm=arm,**info))
        # Preserve the individual native receipts in memory.
        result = SimpleNamespace(**vars(t))
        result.steps_used, result.constraint = total, info
        if 'reason' in info:
            result.ok = result.reached = False
            result.status = 'constraint_stopped'
            result.message = info['reason'] + ': ' + t.message
        return result

    robo.review_move, robo.move = review, move
