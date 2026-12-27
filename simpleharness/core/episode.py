"""Common isolated Cell loop for native benchmark adapters."""
import base64
import hashlib
import json
from pathlib import Path
from subprocess import TimeoutExpired
from time import perf_counter

import numpy as np

from simpleharness._paths import ROOT, cell_source_path
from simpleharness.manipulation.aligned import Controller
from simpleharness.core.worker import receive, send, worker, cell_source

HERE = Path(__file__).resolve().parent
GUIDE = (HERE/'guide.txt').read_text()
LIMITS = dict(robotwin=(40,7200),robodojo=(100,5400))


def program():
    preamble = 'FEEDBACK=True\nimport sys, types\n'
    for name in ('geometry','r5_kinematics','r5_motion','r5_dual'):
        src = cell_source_path(name).read_text()
        preamble += f"m=sys.modules['{name}']=types.ModuleType('{name}')\nexec({src!r},m.__dict__)\n"
    base = (ROOT/'simpleharness/adapters/robotwin/worker.py').read_text()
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


def run(source, benchmark, instruction, reply, record, *, backend=None, spawn=worker, condition="full"):
    replies,budget_s = LIMITS[benchmark]
    controller,script,guide = Controller,program(),GUIDE
    if condition == 'basic' and benchmark == 'robotwin':
        from simpleharness.adapters.robotwin.ablation import BasicController, basic_api
        controller = BasicController
        script,guide = basic_api(script,guide)
    elif condition != 'full':
        raise ValueError('Unknown ablation condition')
    ctrl = controller(source,benchmark,backend)
    capabilities = dict(arms=['left','right'],sync=True,depth=False,look=benchmark=='robotwin',grip_measured=benchmark=='robotwin',
                        feedback_resolution='native_step')
    result = loop(ctrl,benchmark,instruction,reply,record,script,guide,replies,budget_s,
                  capabilities,'hexashell-v2' if backend is None else 'injected',spawn=spawn)
    return dict(result,camera_source=ctrl.vision.source,table=plain(ctrl.table))


COMMON = """Use only current public observations. Recheck each clause of the original instruction.
Before a dependent motion inspect measured grip, last_event and actual object displacement.
Unknown or possible contact is inconclusive. Reobserve after motion errors or suspected loss.
Before FINISH check each requested item against the current scene, including similar items
left at the source, support at each destination and any requested closure.
No saved task skills. Use only capabilities reported by the current platform.
"""


def core_digest():
    files = [Path(__file__), HERE/'worker.py', HERE.parent/'feedback/grip.py',
             HERE.parent/'manipulation/primitives.py', HERE.parent/'perception/inspection.py']
    return hashlib.sha256(b'\0'.join(path.read_bytes() for path in files)).hexdigest()


def adapter_digest(benchmark):
    package = HERE.parent
    adapters = {
        'robotwin': ('robotwin/policy.py', 'robotwin/observations.py', 'robotwin/ablation.py'),
        'robodojo': ('robodojo/model.py', 'robodojo/robodojo_motion.py'),
        'llm4robot': ('llm4robot/policy.py', 'llm4robot/r5.py', 'llm4robot/r5_objects.py',
                      'llm4robot/r5_hand.json', 'llm4robot/r5_body.json'),
        'robosuite': ('robosuite/environment.py', 'robosuite/policy.py', 'robosuite/proxy.py', 'robosuite/hexa.py',
                      'robosuite/native_full.py', 'robosuite/panda_chains.py', 'robosuite/biforge_full.py',
                      'robosuite/biforge_single.py', 'libero/policy.py'),
        'libero-pro': ('libero/policy.py', 'libero/libero_rgb.py', 'libero/rgb.py'),
    }
    files = [package/'adapters'/p for p in adapters[benchmark]]
    if benchmark == 'llm4robot':
        # Host-only prechecks and tracking can change without changing the Cell.
        r5 = package/'adapters/llm4robot'
        files.extend(f for f in sorted(r5.glob('r5_*.py')) if f not in files)
        files.append(HERE/'skills.py')
    if benchmark in ('robotwin','robodojo','robosuite'):
        files.extend(package/p for p in ('manipulation/aligned.py', 'manipulation/aligned_motion.py',
                                         'perception/aligned_vision.py', 'perception/stereo.py',
                                         'manipulation/x5.py', 'manipulation/x5_motion.py',
                                         'perception/geometry.py', 'adapters/llm4robot/r5_kinematics.py',
                                         'adapters/llm4robot/r5_regrasp.py'))
    return hashlib.sha256(b'\0'.join(path.read_bytes() for path in files)).hexdigest()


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
            # Previews (including failed IK), sensor queries and diagnostics all
            # stay in the audit log. Only native motion advances the step ledger.
            if source.step > row['step']:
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
            if hasattr(ctrl, 'append_crops'):
                frames = ctrl.append_crops(packet, frames)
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
