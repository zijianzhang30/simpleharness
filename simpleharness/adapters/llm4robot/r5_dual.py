"""Object-independent operations on two measured R5 end effectors."""
import numpy as np

if __package__:
    from .r5_kinematics import matrix, quaternion, rotation
    from .r5_motion import measured, preview
else:
    from r5_kinematics import matrix, quaternion, rotation
    from r5_motion import measured, preview


def _xyz(value):
    v = np.array(value, dtype=float)
    if v.shape != (3,) or not np.isfinite(v).all():
        raise ValueError('expected finite world XYZ')
    return v


def _pose(pose, fallback):
    p, q = fallback if pose is None else pose
    q = np.array(fallback[1] if q is None else q, dtype=float)
    matrix(q)
    return _xyz(p), q


def _apply(pose, dr, origin, target, spin=True):
    p, q = pose
    return target + dr @ (p-origin), quaternion(dr @ matrix(q)) if spin else q.copy()


def _relative(left, right):
    """Left TCP expressed in right TCP axes."""
    inv = matrix(right[1]).T
    return inv @ (left[0]-right[0]), inv @ matrix(left[1])


class Check(dict):
    """Allow both dictionary and attribute lookup for preview fields."""
    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError:
            raise AttributeError(key) from None


class Pair:
    """A single snapshot. All methods are previews with no native side effects."""

    def __init__(self, geometry, state):
        self._geometry = geometry
        self._state = state
        self.posture = None
        if 'body' in geometry:
            if __package__:
                from .r5_posture import Posture
            else:
                from r5_posture import Posture
            self.posture = Posture(geometry['body'],geometry,state)
        self.left = _pose(None, measured(state,'left'))
        self.right = _pose(None, measured(state,'right'))

    def check(self, left=None, right=None, obstacles=None, margin=.003):
        info = Check(preview(self._geometry, self._state, left, right, obstacles, margin))
        if left is not None and right is not None and self._state.get('sync_available') is False:
            info.update(passed=False, reasons=['sync_unavailable'])
        if self.posture is not None:
            info['posture'] = {arm:self.posture.check(arm,*pose)
                               for arm,pose in [('left',left),('right',right)] if pose is not None}
            info['passed'] &= all(p['passed'] for p in info['posture'].values())
        return info

    def relative(self, left=None, right=None):
        p, r = _relative(_pose(left,self.left), _pose(right,self.right))
        return p, quaternion(r)

    def arc(self, center, axis, deg, shift=(0.,0.,0.), spin=True, left=None, right=None):
        """Apply one world rotation then translation to two poses, in L,R order."""
        origin = _xyz(center)
        target = origin + _xyz(shift)
        if not np.isfinite(deg):
            raise ValueError('expected finite degrees')
        dr = rotation(axis, np.deg2rad(deg))
        return tuple(_apply(_pose(p,base), dr, origin, target, spin)
                     for p,base in ((left,self.left),(right,self.right)))

    def coupled(self, arm, target, other=None):
        """Apply the change of one measured TCP to the other supplied world pose."""
        if arm not in ('left','right'):
            raise ValueError('expected left or right')
        ref, free = (self.left,self.right) if arm=='left' else (self.right,self.left)
        goal = _pose(target, ref)
        dr = matrix(goal[1]) @ matrix(ref[1]).T
        mapped = _apply(_pose(other,free), dr, ref[0], goal[0])
        return (goal,mapped) if arm=='left' else (mapped,goal)


def bind_dual(robo, geometry):
    class Snapshot(Pair):
        def check(self, *args, **kwargs):
            if 'sync_available' in self._state and robo.state()['step'] != self._state['step']:
                raise ValueError('Refresh robo.pair() after movement')
            return super().check(*args, **kwargs)

    def snapshot():
        return Snapshot(geometry, robo.state())

    def dual(left=None, right=None, *, preview=False):
        if type(preview) is not bool:
            raise ValueError('preview must be boolean')
        if preview:
            result = snapshot().check(left, right)
            result.update(ok=result.passed, steps_used=0)
            return result
        if left is None and right is None:
            raise ValueError('supply at least one target')
        if left is not None and right is not None:
            return robo.sync(left,right)
        if left is None:
            return robo.move('right',*right)
        return robo.move('left',*left)

    robo.pair = snapshot
    robo.preview = lambda *args, **kw: snapshot().check(*args, **kw)
    robo.dual = dual


def prepare(geometry, state, op, args, sync_available):
    """Apply the same measured-state check to every proposed motion."""
    if op == 'sync':
        left,right = args
        if left is None or right is None:
            raise ValueError('sync needs both poses')
    elif op == 'move':
        arm,xyz,q = args
        if arm not in ('left','right'):
            raise ValueError('expected left or right')
        left,right = ((xyz,q),None) if arm=='left' else (None,(xyz,q))
    else:
        raise ValueError('expected move or sync')
    pair = Pair(geometry,state)
    targets = _pose(left,pair.left), _pose(right,pair.right)
    info = pair.check(left,right)
    reasons = []
    if op=='sync' and not sync_available:
        reasons.append('sync_unavailable')
    reasons.extend(arm+'_ik' for arm,ok in info['reachable'].items() if not ok)
    for arm,report in info.get('posture',{}).items():
        reasons.extend(arm+'_'+reason for reason in report['reasons'] if reason!='ik')
    if info['hand_gap_m'] < .003:
        reasons.append('hand_clearance')
    info.update(reasons=reasons,passed=not reasons)
    return targets,info


def residual(targets, state):
    """Compare desired and measured left-in-right transforms, independent of world."""
    actual = [_pose(None,measured(state,a)) for a in ('left','right')]
    p,r = _relative(*targets)
    x,y = _relative(*actual)
    cos_angle = np.clip((np.trace(r.T@y)-1)/2,-1.,1.)
    return dict(m=float(np.linalg.norm(x-p)),deg=float(np.rad2deg(np.arccos(cos_angle))))
