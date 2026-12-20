"""Kinematic previews for the simulated R5. No solver, planner or simulator imports."""
from math import atan2, cos, sin, acos, hypot, pi

import numpy as np


def unit(value):
    v = np.asarray(value, dtype=float)
    if v.shape != (3,) or not np.isfinite(v).all() or np.linalg.norm(v) < 1e-8:
        raise ValueError("expected a nonzero direction")
    return v / np.linalg.norm(v)


def rotation(axis, angle):
    x, y, z = unit(axis)
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + sin(angle)*k + (1-cos(angle))*(k@k)


def matrix(quat):
    q = np.asarray(quat, dtype=float)
    if q.shape != (4,) or not abs(np.linalg.norm(q)-1) < .001:
        raise ValueError("expected a WXYZ unit quaternion")
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def quaternion(r):
    # Largest eigenvector of the symmetric quaternion outer product, including pi.
    k = np.empty((4,4))
    k[0,0] = 1 + r.trace()
    k[1:,0] = k[0,1:] = [r[2,1]-r[1,2], r[0,2]-r[2,0], r[1,0]-r[0,1]]
    k[1:,1:] = r + r.T + np.eye(3)*(1-r.trace())
    q = np.linalg.eigh(k)[1][:,-1]
    return q if q[0] >= 0 else -q


def orient(forward, closing):
    x = unit(forward)
    z = unit(np.cross(x, closing))
    return quaternion(np.column_stack([x, np.cross(z, x), z]))


def rz(a):
    return np.array([[cos(a), -sin(a), 0], [sin(a), cos(a), 0], [0,0,1]])


def ry(a):
    return np.array([[cos(a), 0, sin(a)], [0,1,0], [-sin(a),0,cos(a)]])


# R5a URDF. Collapse the opposed X half-turns (3.1416 rad), cancelling Y and Z
# offsets, and the final 25.286 mm + 140 mm along the forward TCP axis.
def forward(joints):
    a,b,c,d,e,f = joints
    g = b-c-d
    r = rz(a) @ ry(g) @ rz(-e) @ rotation([1,0,0],f)
    p = rz(a) @ (np.array([.02,0,.1035]) + ry(b)@[-.264,0,0]
                 + ry(b-c)@[.245,0,.06] + ry(g)@[.073914,0,0])
    return p+.165286*r[:,0], r


def solutions(xyz, r):
    """Both base, wrist and elbow branches. Singular branches can be missed."""
    x,y,z = xyz - .165286*r[:,0]
    l2,l3 = .264, hypot(.245,.06)
    for sign in (1,-1):
        a = atan2(sign*y,sign*x)
        t = rz(-a) @ r
        for flip in (1,-1):
            g = atan2(-flip*t[2,0],flip*t[0,0])
            e = atan2(-t[1,0],flip*hypot(t[0,0],t[2,0]))
            wrist = rz(e) @ ry(-g) @ t
            f = atan2(wrist[2,1],wrist[1,1])
            u = sign*hypot(x,y) - .02 - .073914*cos(g)
            v = .1035 - z - .073914*sin(g)
            cosine = (u*u+v*v-l2*l2-l3*l3)/(2*l2*l3)
            if abs(cosine) > 1 + 1e-9:
                continue
            for delta in (acos(np.clip(cosine,-1,1)), -acos(np.clip(cosine,-1,1))):
                b = atan2(v,u) - atan2(l3*sin(delta),l2+l3*cos(delta)) - pi
                c = atan2(-.06,.245) - delta - pi
                q = (np.array([a,b,c,b-c-g,e,f])+pi)%(2*pi)-pi
                if np.max(np.abs(q)) <= 2.5:
                    yield q


class Reach:
    """Infer the base from measured state. Arm role labels can differ from asset names."""
    def __init__(self, state, arm):
        self.joints = np.asarray(state['joints_rad'][arm])
        self.pos = np.array(state['tcp'][arm]['xyz'])
        self.r = matrix(state['tcp'][arm]['quat_wxyz'])
        local, axes = forward(self.joints)
        self.base_r = self.r @ axes.T
        self.base = self.pos - self.base_r @ local

    def check(self, xyz, quat=None):
        p = np.asarray(xyz, dtype=float)
        if p.shape != (3,) or not np.isfinite(p).all():
            raise ValueError('expected finite XYZ')
        r = self.r if quat is None else matrix(quat)
        options = list(solutions(self.base_r.T@(p-self.base),self.base_r.T@r))
        if not options:
            return None
        return min(options, key=lambda q: np.linalg.norm(q-self.joints))

    def arc(self, center, axis, deg, rise=0., spin=True):
        dr = rotation(axis,np.deg2rad(deg))
        p = center + dr @ (self.pos-center) + rise*unit(axis)
        return p, quaternion(dr@self.r if spin else self.r)

    def candidates(self, xyz, forward, closing, cone=30., limit=4):
        """Sample approach directions while preserving the desired closing plane."""
        x = unit(forward)
        y = unit(np.cross(np.cross(x,closing),x))
        z = np.cross(x,y)
        found = []
        for angle in np.deg2rad([0,cone/3,2*cone/3,cone]):
            for phi in np.arange(0,2*pi,pi/4) if angle else (0.,):
                approach = cos(angle)*x + sin(angle)*(cos(phi)*y+sin(phi)*z)
                for side in (1,-1):
                    quat = orient(approach,side*y)
                    q = self.check(xyz,quat)
                    if q is not None:
                        score = np.linalg.norm(q-self.joints) + 3*angle + .1/(2.55-max(abs(q)))
                        found.append((score,quat))
        return [q for _,q in sorted(found,key=lambda row:row[0])[:limit]]
