"""R5a link transforms from exported URDF joints and measured TCP state."""
import numpy as np

if __package__:
    from .r5_kinematics import Reach, matrix, orient, quaternion, rotation
else:
    from r5_kinematics import Reach, matrix, orient, quaternion, rotation


GUIDE = """
robot_geometry gives the world XYZ origins of base, link1 through link6
in order, base WXYZ, and joint margin in radians. Joint limits +/-2.5 rad.
robo.links(arm,joints=None) returns world (xyz,WXYZ) poses keyed by base,
link1 through link6 and tcp. robo.axes(q) gives world axes as columns.
robo.orient(forward,closing) gives WXYZ. r=robo.reach(arm) exposes .pos,
.r (rotation), .joints, .base and .base_r. r.check(xyz,quat=None) gives
endpoint IK joints or None. IK alone cannot verify collision-free motion.
"""


class Chain:
    def __init__(self, body):
        axes = np.eye(3)
        self.joints = []
        for joint in body['joints']:
            a,b,c = joint['rpy']
            fixed = rotation(axes[2],c) @ rotation(axes[1],b) @ rotation(axes[0],a)
            self.joints.append((np.asarray(joint['xyz']), fixed, joint['axis']))
        self.tcp = np.asarray(body['tcp'])

    def frames(self, reach, joints=None):
        q = np.asarray(reach.joints if joints is None else joints, dtype=float)
        if q.shape != (6,) or not np.isfinite(q).all():
            raise ValueError('expected six finite R5 joint angles')
        p,r = reach.base,reach.base_r
        frames = [(p,r)]
        for angle,(xyz,fixed,axis) in zip(q,self.joints):
            p = p + r @ xyz
            r = r @ fixed @ rotation(axis,angle)
            frames.append((p,r))
        frames.append((p+r@self.tcp,r))
        return frames


def describe_links(body, state):
    chain = Chain(body)
    summary = {}
    for arm in ('left','right'):
        r = Reach(state,arm)
        frames = chain.frames(r)
        summary[arm] = dict(origins_xyz=np.round([p for p,_ in frames[:-1]],5).tolist(),
                            base_wxyz=quaternion(r.base_r).round(6).tolist(),
                            min_margin_rad=round(float(2.5-max(abs(r.joints))),4))
    return summary


def bind_links(robo,body):
    chain = Chain(body)

    def links(arm,joints=None):
        frames = chain.frames(Reach(robo.state(),arm),joints)
        names = ['base',*(f'link{k}' for k in range(1,7)),'tcp']
        return {k:(p,quaternion(r)) for k,(p,r) in zip(names,frames)}

    robo.links = links
    robo.reach = lambda arm: Reach(robo.state(),arm)
    robo.axes = matrix
    robo.orient = orient
