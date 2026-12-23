"""Serve a single RoboTwin simulation. Only RGB and measured robot state cross the boundary."""
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import subprocess
from time import perf_counter

import numpy as np
from PIL import Image
from hexashell.benches.robotwin.sim import TwinSim, P
from hexashell.benches.robotwin.rig import ROBOTWIN
from hexashell.motion.chain import ArmChain
from simpleharness.core.worker import worker, send, receive
from simpleharness.legacy.robotwin import Controller, CAMS, ARMS

ROOT = Path(__file__).resolve().parents[2]


FEEDBACK = os.environ.get('ROBOTWIN_PROFILE') == 'feedback'


def program():
    source = (ROOT/'simpleharness/perception/geometry.py').read_text()
    return (f"FEEDBACK={FEEDBACK}\n" + "import types, sys\nm=sys.modules['geometry']=types.ModuleType('geometry')\n"
            + f"exec({source!r},m.__dict__)\n" + Path(__file__).with_name('worker.py').read_text())


def log(name, row):
    with Path(name+'.jsonl').open('a') as f:
        print(json.dumps(row, allow_nan=False), file=f)


def image(a, name):
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, format='PNG')
    Path(name+'.png').write_bytes(buf.getvalue())
    return base64.b64encode(buf.getvalue()).decode()


def execute(proc, ctrl, code, deadline):
    send(proc.stdin, code)
    while not ctrl.sim.over:
        request = receive(proc.stdout, deadline, 1 << 20)
        op = request['op']
        if op == 'done':
            return str(request['output'])[-5000:]
        try:
            value = ctrl.dispatch(op, request['args'])
            if isinstance(value, np.ndarray):
                answer = dict(array=base64.b64encode(value.tobytes()).decode(), shape=value.shape)
            else:
                answer = dict(value=value)
        except (TypeError, ValueError, KeyError, IndexError) as exc:
            answer = dict(error=str(exc)[:350])
        if op in ('act', 'route', 'carry', 'locate'):
            log('calls', dict(args=request['args'], **answer))
        if not ctrl.sim.over:
            send(proc.stdin, answer)
    return ''


def main(task, seed, tag):
    seed = int(seed)
    if seed not in P.seeds(task, 'learn') or P.instruction_kind(seed) != 'seen':
        raise ValueError('Unexpected split')
    tx, rx = os.fdopen(5, 'wb', buffering=0), os.fdopen(4, 'rb', buffering=0)
    sim = TwinSim(str(Path.cwd()/'scratch'))
    proc = None
    try:
        facts = sim.open(task, seed)
        chains = {a:ArmChain.for_arm(a, ROBOTWIN) for a in ARMS}
        for a, r in sim.proprio().items():
            if not np.allclose(chains[a].flange(r['joints']), r['flange'], atol=.002):
                raise RuntimeError('URDF check failed')
        controller = Controller
        if FEEDBACK:
            from simpleharness.legacy.robotwin_feedback import FeedbackController
            controller = FeedbackController
        ctrl = controller(sim, chains, lambda r: log('actions', r))
        meta = dict(facts, tag=tag, gpu=os.environ['CUDA_VISIBLE_DEVICES'], depth=False,
                    skill=False, split='learn', scene='demo_randomized', replies=P.REPLIES,
                    budget_s=P.EPISODE_S, simulator_sha256=hashlib.sha256(Path(sys.modules[TwinSim.__module__].__file__).read_bytes()).hexdigest())
        if FEEDBACK:
            meta.update(feedback=True, table=ctrl.table, camera_source='simulator')
        Path('settings.json').write_text(json.dumps(meta, indent=2))
        proc = worker(program())
        ctrl.capture()
        start = perf_counter()
        end = start + P.EPISODE_S
        output = ''
        turns = 0
        reason = 'reply_limit'
        try:
            for turn in range(1, P.REPLIES+1):
                frames = ctrl.capture()['images']
                packet = dict(instruction=sim.instruction, state=ctrl.state(), turn=turn,
                              output=output, remaining_s=round(end-perf_counter(),1))
                log('observations', packet)
                images = [image(frames[c], f'{turn:02d}-{c}') for c in CAMS]
                send(tx, dict(packet=packet, images=images))
                response = receive(rx, end, 1 << 20)
                turns = turn
                code = response['code']
                log('cells', dict(turn=turn, code=code))
                if code.strip() == 'FINISH':
                    reason = 'finish'
                    break
                output = execute(proc, ctrl, code, end)
                if sim.over:
                    reason = 'native_success' if sim.success else 'step_limit'
                    break
        except TimeoutError:
            reason = 'time_limit'
        result = dict(meta, turns=turns, seconds=round(perf_counter()-start, 2), reason=reason,
                      **sim.status())
        Path('result.json').write_text(json.dumps(result, indent=2))
        send(tx, dict(result=result))
    finally:
        if proc is not None:
            proc.stdin.close()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        sim.close()


if __name__ == '__main__':
    main(*sys.argv[1:])
