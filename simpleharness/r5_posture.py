"""Endpoint screening for tabletop arms. Only uses the public R5 robot model."""
import numpy as np
if __package__:
    from .r5_kinematics import Reach, matrix, solutions
    from .r5_sweep import Sweep, _minimum
else:
    from r5_kinematics import Reach, matrix, solutions
    from r5_sweep import Sweep, _minimum


GUIDE = """
robo.posture(arm,xyz,quat=None) estimates endpoint geometry across IK
branches. Inspect passed, reasons, below_mount_m, self_gap_m. Deep elbow or
wrist drops below the base mounting plane, or non-neighbour link overlap,
can explain native IK failures. Change approach direction or work location
rather than only rolling the wrist. matches and turn_options screen out
such poses. The mount plane is a tabletop approximation, not a measured
support. No check guarantees native IK, path clearance, contact or safety.
"""


class Posture:
    def __init__(self,body,geometry,state):
        self.model = Sweep(body,geometry,state)

    def check(self,arm,xyz,quat=None):
        i = ('left','right').index(arm)
        r = self.model.reach[i]
        p = np.asarray(xyz,dtype=float)
        if p.shape!=(3,) or not np.isfinite(p).all():
            raise ValueError('expected finite XYZ')
        axes = r.r if quat is None else matrix(quat)
        choices = []
        for q in solutions(r.base_r.T@(p-r.base),r.base_r.T@axes):
            shape,_ = self.model.shape(i,q)
            # Exclude fixed mount and moving finger pads from the plane test.
            low = min(float(group[2][2]) for group in shape[2:-1])
            drop = max(0.,float(r.base[2])-low)
            gap,_ = _minimum(shape,shape,(.05,None))
            reasons = []
            # Allow centimetres for mount offset and approximate sphere covers.
            if drop > .03:
                reasons.append('below_mount')
            if gap < -.01:
                reasons.append('self_overlap')
            result = dict(passed=not reasons,reasons=reasons,below_mount_m=drop,
                          self_gap_m=float(gap))
            choices.append((len(reasons),float(np.linalg.norm(q-r.joints)),result))
        if not choices:
            return dict(passed=False,reasons=['ik'],below_mount_m=None,self_gap_m=None,branches=0)
        best = min(choices,key=lambda row:row[:2])[2]
        return dict(best,branches=len(choices))

    def accepts(self,arm,p,q):
        return self.check(arm,p,q)['passed']
