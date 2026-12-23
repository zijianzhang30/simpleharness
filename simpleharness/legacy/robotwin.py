"""RGB-only SimpleHarness adapter. Native RoboTwin owns all steps and scoring."""
import math
import numpy as np

from simpleharness.manipulation.x5 import ARMS, fingertip, inverse, orientation, plan, position, resample
from simpleharness.adapters.robotwin.observations import CAMS


def public_state(raw, step, horizon):
    state = dict(step=step, remaining=horizon-step)
    for arm, r in raw.items():
        state[arm] = dict(xyz=fingertip(r).round(5).tolist(), R=r['flange'][:3, :3].round(6).tolist(),
                          q=r['joints'].round(5).tolist(), command=round(r['grip_command'], 4),
                          opening=round(r['gripper'], 4), gap=round(max(0., .11*r['gripper']-.02), 5))
    return state


class Controller:
    def __init__(self, sim, chains, record):
        self.sim, self.chains, self.record = sim, chains, record
        self.horizon = sim.status()['horizon']
        self.cache = None

    def state(self):
        return public_state(self.sim.proprio(), self.sim.step, self.horizon)

    def capture(self):
        if self.cache is None:
            self.cache = self.sim.observe(depth=False, robot_mask=False)
            if self.cache['depth'] or self.cache['robot']:
                raise RuntimeError('non-RGB observation')
        return self.cache

    def act(self, poses=None, grips=None, linear=False, preview=False, wait=0):
        init = self.sim.proprio()
        start = self.sim.step
        poses, grips = poses or {}, grips or {}
        if not set(poses).union(grips) <= set(ARMS):
            raise ValueError('unknown arm')
        if not 0 <= wait <= 60 or any(not 0 <= v <= 1 for v in grips.values()):
            raise ValueError('invalid opening or wait')
        paths = {a: plan(self.chains[a], init[a], pose, linear) for a, pose in poses.items()}
        return self.execute_paths(init, start, paths, poses, grips, preview, wait)

    def execute_paths(self, init, start, paths, poses, grips, preview=False, wait=0, stop=None):
        """Execute the same joint paths that were checked, with an optional feedback stop."""
        count = max([1, int(wait)] + [len(path)-1 for path in paths.values()] +
                    [math.ceil(abs(g-init[a]['grip_command'])/.18)+1 for a,g in grips.items()])
        if preview:
            return dict(steps=count, q={a:path[-1].tolist() for a,path in paths.items()})
        stopped = None
        for i in range(1, count+1):
            if self.sim.over:
                break
            target = []
            for a in ARMS:
                q = resample(paths[a], i, count) if a in paths else init[a]['target']
                g = init[a]['grip_command']
                g += (grips.get(a, g)-g)*min(1., i/max(1, count-1))
                target.extend([*q.tolist(), g])
            self.sim.act(target)
            self.cache = None
            self.record(dict(step=self.sim.step, target=target, success=self.sim.success))
            if stop is not None and not self.sim.over:
                stopped = stop(self.state())
                if stopped:
                    break
        state = self.state()
        errors = {a:float(np.linalg.norm(position(p[0])-state[a]['xyz'])) for a,p in poses.items()}
        result = dict(ok=all(e < .012 for e in errors.values()), error_m=errors,
                      steps_used=self.sim.step-start, state=state)
        if stopped:
            result.update(ok=False, stopped=stopped)
        return result

    def dispatch(self, op, args):
        if op == 'state':
            return self.state()
        if op == 'act':
            return self.act(*args)
        if op in ('image','camera'):
            name, = args
            if name not in CAMS:
                raise ValueError('unknown camera')
            if op == 'image':
                return self.capture()['images'][name]
            c = self.capture()['cameras'][name]
            return dict(fx=c['focal'], fy=c['focal_y'], center=c['center'], pose=c['pose'].tolist())
        raise ValueError('unsupported operation')
