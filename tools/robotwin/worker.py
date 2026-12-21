"""Persistent Cell process in the networkless SimpleHarness worker."""
import base64
import contextlib
import io
import json
import math
import sys
import traceback
from types import SimpleNamespace

import numpy as np
from geometry import Camera, triangulate


def encode(obj):
    if isinstance(obj, (np.ndarray, np.generic)):
        return obj.tolist()
    raise TypeError(type(obj).__name__)


def send(msg):
    print(json.dumps(msg, default=encode, allow_nan=False), file=sys.__stdout__, flush=True)


def call(op, *args):
    send(dict(op=op, args=args))
    r = json.loads(input())
    if 'error' in r:
        raise ValueError(r['error'])
    if 'array' in r:
        return np.frombuffer(base64.b64decode(r['array']), dtype=np.uint8).reshape(r['shape'])
    return r['value']


class Frame:
    def __init__(self, name):
        self.rgb = call('image', name)
        self.step = call('state')['step']
        m = call('camera', name)
        cx, cy = m['center']
        k = np.array([[m['fx'],0,cx],[0,m['fy'],cy],[0,0,1]])
        self.cam = Camera(k, np.array(m['pose']) @ np.diag([1.,-1.,-1.,1.]),
                          self.rgb.shape[1], self.rgb.shape[0])

    def plane(self, row, col, z):
        t = self.cam.camera_to_world
        direction = t[:3,:3] @ self.cam.ray((row,col))
        distance = (z-t[2,3])/direction[2]
        if distance <= 0:
            raise ValueError('plane behind camera')
        return t[:3,3]+distance*direction


memory = []


def act(poses=None, grips=None, linear=False, preview=False, wait=0):
    result = SimpleNamespace(**call('act', poses, grips, linear, preview, wait))
    if not preview:
        memory.append(result)
    return result


robo = SimpleNamespace(
    state=lambda: call('state'), observe=lambda camera='head': Frame(camera), act=act,
    move=lambda arm, xyz, rot=None, linear=False: act({arm:(xyz,rot)}, linear=linear),
    sync=lambda left, right, linear=False: act({'left':left,'right':right}, linear=linear),
    gripper=lambda arm, opening: act(grips={arm:opening}),
    wait=lambda n=1: act(wait=n))
if FEEDBACK:
    def motion(op, args, preview):
        result = SimpleNamespace(**call(op, *args, preview))
        if not preview:
            memory.append(result)
        return result

    robo.route = lambda poses, linear=False, exchange=False, preview=True: motion(
        'route', [poses, linear, exchange], preview)
    robo.carry = lambda center, separation=None, preview=True: motion(
        'carry', [center, separation], preview)
    robo.locate = lambda camera, pixel, z=None, pair=None: call('locate', camera, pixel, z, pair)

env = dict(robo=robo, memory=memory, triangulate=triangulate, math=math, np=np)
for line in sys.stdin:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        try:
            exec(compile(json.loads(line), '<cell>', 'exec'), env)
        except BaseException:
            traceback.print_exc(limit=5)
    send(dict(op='done', output=buf.getvalue()[-5000:]))
