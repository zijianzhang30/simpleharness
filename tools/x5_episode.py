"""Run one initialized native task through SimpleHarness's isolated Python Cells."""
import base64
import json
from pathlib import Path
from subprocess import TimeoutExpired
from time import perf_counter

import numpy as np

from simpleharness.core.worker import receive, send, worker
from simpleharness.manipulation.x5 import ARMS

ROOT = Path(__file__).resolve().parents[1]


def program():
    geometry = (ROOT/'simpleharness/perception/geometry.py').read_text()
    source = (ROOT/'simpleharness/adapters/robotwin/worker.py').read_text()
    return ("FEEDBACK=False\nimport sys, types\n"
            "m=sys.modules['geometry']=types.ModuleType('geometry')\n"
            f"exec({geometry!r},m.__dict__)\n" + source)


def state(obs):
    return dict(step=obs['step'], remaining=obs['remaining'], **obs['arms'])


def dispatch(session, obs, op, args):
    if op == 'state':
        return state(obs)
    if op == 'image':
        return obs['images'][args[0]]
    if op == 'camera':
        if args[0] not in obs['cameras']:
            raise ValueError('Camera calibration unavailable. Use the RGB turn images.')
        camera = obs['cameras'][args[0]]
        k = camera.intrinsics
        gl = camera.camera_to_world @ np.diag([1., -1., -1., 1.])
        return dict(fx=k[0,0], fy=k[1,1], center=k[:2,2].tolist(), pose=gl.tolist())
    if op != 'act':
        raise ValueError('Unsupported operation')
    poses, grips, linear, preview, wait = args
    if type(wait) is not int or not 0 <= wait <= 60:
        raise ValueError('Expected 0 to 60 wait steps')
    if wait and (poses or grips):
        raise ValueError('Use a separate wait call')
    if wait > obs['remaining']:
        raise ValueError('Wait exceeds native step limit')
    if not isinstance(poses, (dict, type(None))) or not isinstance(grips, (dict, type(None))):
        raise ValueError('Expected poses and grips keyed by arm')
    start = session.step
    for _ in range(wait or 1):
        result = session.move(poses, grips, linear=linear, preview=preview)
        if preview:
            return dict(steps=wait or result.steps, clearance_m=result.clearance_m,
                        q={a:result.joints[a][-1].tolist() for a in ARMS})
        if session.over:
            return None
    obs.update(session.observe())
    errors = {a: float(np.linalg.norm(np.asarray(t[0])-obs['arms'][a]['xyz']))
              for a, t in (poses or {}).items()}
    return dict(ok=all(v < .012 for v in errors.values()), error_m=errors,
                steps_used=session.step-start, state=state(obs))


def execute(proc, session, obs, code, deadline):
    send(proc.stdin, code)
    while not session.over:
        req = receive(proc.stdout, deadline, 1 << 20)
        if req['op'] == 'done':
            return req['output'][-5000:]
        try:
            value = dispatch(session, obs, req['op'], req['args'])
            if isinstance(value, np.ndarray):
                answer = dict(array=base64.b64encode(value.tobytes()).decode(), shape=value.shape)
            else:
                answer = dict(value=value)
            json.dumps(answer, allow_nan=False)
        except (ValueError, TypeError, IndexError, KeyError) as error:
            answer = dict(error=str(error)[:350])
        if not session.over:
            send(proc.stdin, answer)
    return ''


def run(session, instruction, reply, *, replies, budget_s):
    """reply(packet, images, deadline) supplies one Cell. Native scoring stays in the caller."""
    proc = worker(program())
    turns = 0
    reason = 'reply_limit'
    try:
        send(proc.stdin, "print('ready')")
        if receive(proc.stdout, perf_counter()+30, 4096).get('output') != 'ready\n':
            raise RuntimeError('Worker unavailable')
        deadline = perf_counter()+budget_s
        output = ''
        for _ in range(replies):
            if session.over:
                reason = 'native_end'
                break
            obs = session.observe()
            packet = dict(instruction=instruction, state=state(obs), turn=turns+1,
                          calibrated=list(obs['cameras']), output=output)
            code = reply(packet, obs['images'], deadline)
            turns += 1
            if perf_counter() >= deadline:
                raise TimeoutError('Policy deadline')
            if code.strip() == 'FINISH':
                reason = 'finish'
                break
            output = execute(proc, session, obs, code, deadline)
            if session.over:
                reason = 'native_end'
                break
    except TimeoutError:
        if not turns:
            raise
        reason = 'time_limit'
    finally:
        proc.stdin.close()
        try:
            proc.wait(timeout=10)
        except TimeoutExpired:
            proc.kill()
            proc.wait()
        proc.stdout.close()
    return dict(backend='simpleharness-x5', turns=turns, step=session.step, reason=reason)
