"""Shared X5 geometry and Cartesian planning, independent of simulator and policy."""
import math
from types import SimpleNamespace

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from simpleharness.adapters.llm4robot.r5_links import Chain

ARMS = ('left', 'right')


def transform(position, rotation):
    pose = np.eye(4)
    pose[:3, 3], pose[:3, :3] = position, rotation
    return pose


def vector(node, key):
    v = np.array(node.attrib[key].split(), dtype=float)
    if v.shape != (3,) or not np.all(np.isfinite(v)):
        raise ValueError(f'Invalid URDF {key}')
    return v


class X5Chain:
    """Use the R5 serial-chain math with X5 geometry and base pose from the benchmark."""

    def __init__(self, body, base, limits):
        self.model = Chain(body)
        self.mount = SimpleNamespace(base=base[:3, 3], base_r=base[:3, :3])
        self.low, self.high = np.array(limits).T
        self.tcp_offset = body['tcp'][0]

    def flange(self, q):
        return transform(*self.model.frames(self.mount, q)[-2])

    def grasp_pose(self, q):
        return transform(*self.model.frames(self.mount, q)[-1])

    def jacobian(self, q):
        frames = self.model.frames(self.mount, q)
        tip = frames[-1][0]
        axes = np.array([rot @ j[2] for (_, rot), j in zip(frames[1:7], self.model.joints)])
        origins = np.array([p for p, _ in frames[1:7]])
        return np.vstack((np.cross(axes, tip-origins).T, axes.T)), transform(*frames[-1])

    def points(self, q):
        return np.array([p for p, _ in self.model.frames(self.mount, q)])


def read_arm(urdf, link, names, flange, offset):
    body = dict(tcp=[float(offset), 0., 0.], joints=[])
    limits = []
    for name in names:
        j = urdf.find(f"./joint[@name='{name}']")
        if (j is None or j.get('type') != 'revolute'
                or j.find('parent').get('link') != link):
            raise ValueError(f'Unexpected joint chain at {name}')
        link = j.find('child').get('link')
        origin = j.find('origin')
        axis = vector(j.find('axis'), 'xyz')
        if not np.isclose(np.linalg.norm(axis), 1.):
            raise ValueError('Expected normalized joint axis')
        body['joints'].append(dict(xyz=vector(origin, 'xyz'), rpy=vector(origin, 'rpy'), axis=axis))
        bounds = j.find('limit')
        limits.append([float(bounds.get(k)) for k in ('lower', 'upper')])
    if len(limits) != 6 or link != flange:
        raise ValueError('Expected six joints ending at the flange')
    return body, limits


def position(p):
    x = np.asarray(p, float)
    if x.shape != (3,) or not np.isfinite(x).all():
        raise ValueError('expected finite XYZ')
    return x


def orientation(value):
    if np.isscalar(value):
        if not math.isfinite(value):
            raise ValueError('expected finite closing yaw')
        c, s = math.cos(value), math.sin(value)
        return np.array([[0., c, s], [0., s, -c], [-1., 0., 0.]])
    r = np.asarray(value, float)
    if r.shape != (3, 3) or not np.allclose(r.T @ r, np.eye(3), atol=.002) or np.linalg.det(r) < .99:
        raise ValueError('provide closing yaw in radians or a 3x3 rotation')
    return r


def inverse(chain, q0, goal, rot):
    """Bounded least squares using the X5 URDF, with a measured-state warm start."""
    def residual(q):
        pose = chain.grasp_pose(q)
        delta = Rotation.from_matrix(pose[:3, :3] @ rot.T).as_rotvec()
        return np.r_[pose[:3, 3] - goal, .13 * delta]

    def jac(q):
        j, _ = chain.jacobian(q)
        j[3:] *= .13
        return j

    seeds = [q0, [0, 1.2, 1.4, 0, 1.0, 0], [0, 1.3, 1.1, 0, -.8, 0]]
    for roll in (-2.4, 2.4):
        seeds.append([0, 1.25, 1.1, 0, 1., roll])
    for seed in seeds:
        sol = least_squares(residual, np.clip(seed, chain.low, chain.high), jac=jac,
                            bounds=(chain.low, chain.high), max_nfev=36)
        if np.linalg.norm(sol.fun[:3]) < .003 and np.linalg.norm(sol.fun[3:]) < .006:
            return sol.x
    raise ValueError('IK unreachable at this rotation. Try the opposite closing axis or tilt the approach.')


def fingertip(raw):
    flange = raw['flange']
    return flange[:3, 3] + raw.get('tcp_offset', .143) * flange[:3, 0]


def plan(chain, current, pose, linear):
    xyz, rotation = pose
    dest = position(xyz)
    start = fingertip(current)
    initial = current['flange'][:3, :3]
    end = initial if rotation is None else orientation(rotation)
    q = current['joints']
    way = [q]
    dr = Rotation.from_matrix(end @ initial.T).as_rotvec()
    count = max(1, math.ceil(np.linalg.norm(dest-start)/.017), math.ceil(np.linalg.norm(dr)/.13)) if linear else 1
    if count > 90:
        raise ValueError('target outside the arm workspace')
    for u in np.linspace(0., 1., count+1)[1:]:
        r = Rotation.from_rotvec(dr*u).as_matrix() @ initial
        next_q = inverse(chain, q, start + (dest-start)*u, r)
        change = np.max(np.abs(next_q-q))
        if linear and change > .65:
            raise ValueError('joint discontinuity on Cartesian path')
        way.extend(np.linspace(q, next_q, max(1, math.ceil(change/.105))+1)[1:])
        q = next_q
    return np.array(way)


def resample(path, i, count):
    u = i * (len(path)-1) / count
    j = int(u)
    return path[j] + (path[min(j+1, len(path)-1)] - path[j])*(u-j)
