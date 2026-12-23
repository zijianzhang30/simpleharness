"""Hand rotations for LIBERO, no Euler feedback and no additional dependencies."""
from math import atan2, cos, hypot, pi, sin
import numpy as np


def measured(xyzw):
    q = np.asarray(xyzw, dtype=float)
    n = np.linalg.norm(q)
    if q.shape != (4,) or not abs(n - 1.) <= .01:
        raise ValueError("expected a finite unit hand quaternion (xyzw)")
    x, y, z, w = q/n
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def exp(v):
    """Rotation vector in radians to a rotation matrix (Rodrigues)."""
    x, y, z = v
    angle = hypot(x, y, z)
    if not np.isfinite(angle):
        raise ValueError("invalid rotation vector")
    if angle == 0:
        return np.eye(3)
    k = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])/angle
    return np.eye(3) + sin(angle)*k + 2*sin(angle/2)**2*(k@k)


def log(R):
    """Shortest rotation vector, with a stable axis at 180 degrees."""
    skew = .5*np.array([R[2,1]-R[1,2], R[0,2]-R[2,0], R[1,0]-R[0,1]])
    s = np.linalg.norm(skew)
    angle = atan2(s, .5*(np.trace(R)-1.))
    if pi-angle < 1e-5:
        axis = np.linalg.eigh(R+R.T)[1][:,-1]
        if axis @ skew < 0:
            axis = -axis
        return axis*angle
    return skew*(angle/s) if s > 1e-12 else skew


def hand(angles):
    """Downward reference. Heading about world Z, tilt, then twist about hand +Z."""
    pitch, yaw, roll = angles
    return exp((0, 0, yaw)) @ exp((pi+pitch, 0, 0)) @ exp((0, 0, roll))


def angles(R):
    """Canonical tilt, heading and twist. Absorb twist in heading at either pole."""
    x, y, z = R[:,2]
    horizontal = hypot(x, y)
    pitch = atan2(horizontal, -z)
    if horizontal < 1e-10:
        return pitch, atan2(R[1,0], R[0,0]), 0.
    yaw = atan2(-x, y)
    untwisted = hand((pitch, yaw, 0.))
    local = untwisted.T @ R[:,0]
    return pitch, yaw, atan2(local[1], local[0])


def relative(state, delta):
    """Translate in world coordinates and rotate in the measured local hand axes."""
    if hypot(*delta[3:]) > pi:
        raise ValueError("split rotations larger than pi into smaller moves")
    R = measured(state.eef_quat) @ exp(delta[3:])
    return (*[p+d for p,d in zip(state.eef_pos, delta[:3])], *angles(R))


def residual(target, state):
    """World-frame rotation still needed, expressed as a rotation vector."""
    return log(hand(target[3:]) @ measured(state.eef_quat).T)


def distance(target, state):
    return float(np.linalg.norm(residual(target, state)))


SIX_DOF_HINT = """
Full hand orientation is optional. In robo.move(pose=[x,y,z,pitch,yaw,roll]) all angles
are radians. Start pointing down, hand X along world X. Tilt by pitch toward +Y, rotate
the tilted hand about world Z by yaw, then twist about its own approach (+Z) by roll.
state = robo.state(); state.pose6 is the matching measured pose. At vertical, yaw and roll
are redundant. Use pose6, not the two legacy angle readings, to reconstruct orientation.
For robo.move(delta=[dx,dy,dz,rx,ry,rz]), translation is WORLD metres. The last three
values are ONE rotation vector about current HAND axes, norm <= pi radians. rz alone
twists the fingers about their pointing direction without changing the approach.
Three- and five-value calls retain their original meaning. Check t.orientation_error_rad
on 6D moves. Arrival requires position tolerance and t.orientation_tolerance_rad (at most
0.05 rad, tighter for small turns). With diagnostics enabled, six-value moves report the
remaining world rotation as t.diagnostic.remaining_rotvec_world_rad."""
