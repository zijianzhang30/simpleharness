"""Persistent Cell namespace inside a disposable, networkless CPU container."""
import base64
import contextlib
import io
import json
import math
import sys
import traceback
from types import SimpleNamespace

import numpy as np

from geometry import Camera
from heightmap import heightmap


def encode(x):
    if isinstance(x, (np.ndarray, np.generic)):
        return x.tolist()
    raise TypeError(type(x).__name__)


def send(msg):
    print(json.dumps(msg, default=encode, allow_nan=False), file=sys.__stdout__, flush=True)


def request(name, *args):
    send(dict(op=name, args=args))
    answer = json.loads(input())
    if 'error' in answer:
        raise ValueError(answer['error'])
    if 'array' in answer:
        return np.frombuffer(base64.b64decode(answer['array']), dtype=answer['dtype']).reshape(answer['shape'])
    return answer['value']


class Frame:
    def __init__(self, name):
        self.camera = name
        self.rgb = request('image', name)
        self.depth = request('depth', name)
        self.step = request('state')['step']
        meta = request('camera_meta', name)
        if any(meta['distortion']):
            raise ValueError('Rectified camera required')
        pose = np.array(meta['extrinsic_matrix']) @ np.diag([1, -1, -1, 1])
        h, w = self.depth.shape
        self.calibration = Camera(meta['intrinsic_matrix'], pose, w, h)

    def pixel_to_3d(self, row, col):
        return self.calibration.back_project((row, col), self.depth[row, col])

    def heightmap(self, center_xy, n=41, cell_m=.01):
        return heightmap(self.calibration, self.depth, center_xy, n=n, cell_m=cell_m)

    def xyz(self):
        y, x = np.indices(self.depth.shape)
        rays = np.stack([x, y, np.ones_like(y)], -1) @ np.linalg.inv(self.calibration.intrinsics).T
        pose = self.calibration.camera_to_world
        return (rays * np.where(self.depth > 0, self.depth, np.nan)[..., None]) @ pose[:3,:3].T + pose[:3,3]


memory = []


def act(name, *args):
    t = SimpleNamespace(**request(name, *args))
    memory.append(t)
    return t


robo = SimpleNamespace(
    state=lambda: request('state'), observe=lambda camera='overview': Frame(camera),
    move=lambda arm, xyz, quat=None: act('move', arm, xyz, quat),
    gripper=lambda arm, opening: act('gripper', arm, opening),
    sync=lambda left, right: act('sync', left, right))
install(robo)
env = dict(robo=robo, np=np, math=math, memory=memory)
for line in sys.stdin:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        try:
            exec(compile(json.loads(line), '<cell>', 'exec'), env)
        except BaseException:
            traceback.print_exc(limit=4)
    send(dict(op='done', output=buf.getvalue()[-4000:]))
