"""Common isolated Cell loop for native benchmark adapters."""
import base64
import hashlib
import json
from pathlib import Path
from subprocess import TimeoutExpired
from time import perf_counter

import numpy as np

from simpleharness.aligned import Controller
from simpleharness.r5 import receive, send, worker, cell_source

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
GUIDE = (HERE/'guide.txt').read_text()
LIMITS = dict(robotwin=(40,7200),robodojo=(100,5400))


def program():
    preamble = 'FEEDBACK=True\nimport sys, types\n'
    for name in ('geometry','r5_kinematics','r5_motion','r5_dual'):
        src = (ROOT/'simpleharness'/f'{name}.py').read_text()
        preamble += f"m=sys.modules['{name}']=types.ModuleType('{name}')\nexec({src!r},m.__dict__)\n"
    base = (ROOT/'tools/robotwin/worker.py').read_text()
    head,marker,tail = base.partition('env = dict(robo=robo')
    if not marker:
        raise RuntimeError('Incompatible Cell worker')
    return preamble + head + (HERE/'bindings.py').read_text() + '\n' + marker + tail


def plain(value):
    def encode(v):
        if isinstance(v,(np.ndarray,np.generic)):
            return v.tolist()
        raise TypeError(type(v).__name__)
    return json.loads(json.dumps(value,default=encode,allow_nan=False))


def execute(proc, ctrl, code, deadline, record):
    send(proc.stdin, cell_source(code))
    while not ctrl.source.over:
        req = receive(proc.stdout, deadline, 1 << 20)
        op = req['op']
        if op == 'done':
            return req['output'][-5000:]
        start = ctrl.source.step
        try:
            value = ctrl.dispatch(op,req['args'])
            if isinstance(value,np.ndarray):
                answer = dict(array=base64.b64encode(value.tobytes()).decode(),shape=value.shape,dtype=str(value.dtype))
            else:
                answer = dict(value=plain(value))
        except (ValueError, TypeError, IndexError, KeyError) as exc:
            if ctrl.source.step != start:
                raise RuntimeError('Invalid feedback after native actuation') from exc
            answer = dict(error=str(exc)[:350])
        if op not in ('state','image','camera','depth','camera_meta'):
            row = dict(step=start,op=op,**answer)
            if op in ('move','sync','gripper','route','act','carry','turn','release','constraint_event'):
                row['args'] = req['args']
            record(row)
        if not ctrl.source.over:
            send(proc.stdin,answer)
    return ''


def run(source, benchmark, instruction, reply, record, *, backend=None, spawn=worker):
    replies,budget_s = LIMITS[benchmark]
    ctrl = Controller(source,benchmark,backend)
    script = program()
    capabilities = dict(arms=['left','right'],sync=True,depth=False,grip_measured=benchmark=='robotwin',
                        feedback_resolution='native_step')
    result = loop(ctrl,benchmark,instruction,reply,record,script,GUIDE,replies,budget_s,
                  capabilities,'hexashell-v2' if backend is None else 'injected',spawn=spawn)
    return dict(result,camera_source=ctrl.vision.source,table=plain(ctrl.table))


COMMON = """Use only current public observations. Recheck each clause of the original instruction.
Before a dependent motion inspect measured grip, last_event and actual object displacement.
Unknown or possible contact is inconclusive. Reobserve after motion errors or suspected loss.
No saved task skills. Use only capabilities reported by the current platform.
"""


def core_digest():
    files = [Path(__file__),ROOT/'simpleharness/feedback.py',ROOT/'simpleharness/manipulation.py']
    return hashlib.sha256(b'\0'.join(path.read_bytes() for path in files)).hexdigest()


def adapter_digest(benchmark):
    modules = {
        'robotwin':['tools/aligned/robotwin.py','simpleharness/robotwin_feedback.py'],
        'robodojo':['tools/aligned/dojo/model.py','simpleharness/robodojo_motion.py'],
        'llm4robot':['tools/aligned/llm4robot.py','simpleharness/r5.py','simpleharness/r5_objects.py',
                     'simpleharness/r5_hand.json','simpleharness/r5_body.json'],
        'libero-pro':['tools/aligned/libero.py','simpleharness/libero_rgb.py','simpleharness/rgb.py'],
    }[benchmark]
    if benchmark in ('robotwin','robodojo'):
        modules += ['simpleharness/aligned.py','simpleharness/aligned_motion.py',
                    'simpleharness/aligned_vision.py','simpleharness/stereo.py','simpleharness/x5.py']
    return hashlib.sha256(b'\0'.join((ROOT/p).read_bytes() for p in modules)).hexdigest()


def loop(ctrl,benchmark,instruction,reply,record,script,guide,replies,budget_s,capabilities,
         motion,*,spawn=worker,hard_deadline=None):
    source = ctrl.source
    guide = COMMON+guide
    digest = core_digest()
    adapter = adapter_digest(benchmark)
    if not instruction or replies < 1 or budget_s <= 0:
        raise ValueError('Invalid instruction or budget')
    proc = spawn(script)
    turns,reason,output = 0,'reply_limit',''
    try:
        send(proc.stdin,"print('ready')")
        if receive(proc.stdout,perf_counter()+30,4096).get('output') != 'ready\n':
            raise RuntimeError('Cell worker unavailable')
        deadline = perf_counter()+budget_s
        if hard_deadline is not None:
            deadline = min(deadline,hard_deadline)
            if deadline <= perf_counter():
                raise TimeoutError('No remaining policy budget')
        recent = []
        def log(row):
            record(row)
            status = row.get('value')
            if source.step != row['step'] or 'error' in row or (isinstance(status,dict) and 'ok' in status):
                summary = {k:status[k] for k in ('ok','stopped','steps_used','grip','status') if k in status} if isinstance(status,dict) else {}
                recent.append(dict(op=row['op'],step=row['step'],error=row.get('error'),**summary))
                del recent[:-5]
        for turn in range(1,replies+1):
            if source.over:
                reason = 'native_end'
                break
            packet = dict(instruction=instruction,state=plain(ctrl.state()),turn=turn,
                          output=output,remaining_s=round(deadline-perf_counter(),2))
            packet.update(capabilities=capabilities,turns_left=replies-turn+1,transitions=recent.copy())
            if turn == 1:
                packet['api'] = guide
            frames = ctrl.capture()
            if hasattr(ctrl,'enrich'):
                ctrl.enrich(packet,deadline)
            code = reply(packet,frames,deadline)
            turns = turn
            if perf_counter() >= deadline:
                raise TimeoutError('Policy deadline')
            if code.strip() == 'FINISH':
                reason = 'finish'
                break
            output = execute(proc,ctrl,code,deadline,log)
            if source.over:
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
    return dict(backend='simpleharness-aligned',harness_version='shared-v1',benchmark=benchmark,
                motion=motion,capabilities=capabilities,core_sha256=digest,adapter_sha256=adapter,
                guide_sha256=hashlib.sha256(guide.encode()).hexdigest(),
                worker_sha256=hashlib.sha256(script.encode()).hexdigest(),
                turns=turns,step=source.step,reason=reason,skill=False,depth=capabilities['depth'],
                replies=replies,budget_s=budget_s)
