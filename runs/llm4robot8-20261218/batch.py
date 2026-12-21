"""One session per task, one serial queue per GPU. The server owns motion and scoring."""
from client import planner, Event, monotonic
from simpleharness.r5 import cell_source, policy_turns
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import os, io, json, subprocess, base64, time, sys, re
from PIL import Image

root = Path(__file__).resolve().parent
host_config = json.loads((root/'host.local.json').read_text())
base = host_config['base']
if not re.fullmatch(r'/[\w./-]+', base):
    raise ValueError('Expected an absolute remote checkout path without spaces')
if not re.fullmatch(r'[\w.][\w.@-]*', host_config['host']):
    raise ValueError('Expected an SSH host or user@host')
ssh = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', '-o', 'ServerAliveInterval=20',
       '-o', 'StrictHostKeyChecking=yes', '-o', 'UserKnownHostsFile='+os.environ['R5_KNOWN_HOSTS'],
       '-p', str(int(host_config.get('port', 22))), host_config['host']]
tasks = ['L2-02','L2-05','L3-03','L3-04','L2-01','L1-03','L3-02','L3-01']
originals = [f'L{level}-{i:02}' for level, count in enumerate((5,7,4),1)
             for i in range(1,count+1)]

GOAL_CHECK = (
    'Check every clause of the original instruction before FINISH. Track cumulative '
    'object motion separately from wrist motion using fresh measurements. Preserve '
    'direction across resets. Treat missing evidence as unknown. Verify that the '
    'workpiece is supported before releasing a contact. Plan both hands together '
    'before committing to a grasp. Budget actions and use short guarded loops.'
)


def planner_view(obs, instruction):
    if instruction is None:
        return obs
    return dict(obs, instruction=instruction, goal_check=GOAL_CHECK)


def png(payload):
    data = io.BytesIO()
    Image.open(io.BytesIO(base64.b64decode(payload))).save(data, 'PNG', compress_level=1)
    return data.getvalue()


def policy_flags(seed):
    level = os.environ.get('R5_STAGE')
    if level:
        from simpleharness.r5_ablation import STAGES
        if level not in STAGES or any(os.environ.get('R5_'+k)=='1'
                for k in ('PRECISION','CONTACT','JOINT','DUAL','GRIP','COORD')):
            raise ValueError('Use one of R5_STAGE=A/B/C/D/E/F/G/H/I alone')
        return (f'R5_STAGE={level} R5_DEV_SEED={seed} R5_GENERAL=1 R5_ZERO_SHOT=1 '
                f'R5_OVERVIEW={base}/runs/r5-precision-20261218/overview_v2.json')
    coord = os.environ.get('R5_COORD') == '1'
    dual = coord or os.environ.get('R5_DUAL') == '1'
    if dual or os.environ.get('R5_GENERAL') == '1':
        if any(os.environ.get(name) == '1' for name in ('R5_PRECISION','R5_CONTACT','R5_JOINT')):
            raise ValueError('Run R5_GENERAL separately from the legacy profiles')
        flag = 'R5_DUAL=1 ' if dual else ''
        if coord:
            flag += 'R5_COORD=1 '
        return (f'{flag}R5_DEV_SEED={seed} R5_GENERAL=1 R5_ZERO_SHOT=1 R5_GRIP=1 '
                f'R5_OVERVIEW={base}/runs/r5-precision-20261218/overview_v2.json')
    contact = int(os.environ.get('R5_CONTACT') == '1')
    flags = f'R5_CONTACT={contact} R5_DEV_SEED={seed}'
    joint = os.environ.get('R5_JOINT') == '1'
    if joint:
        flags += ' R5_JOINT=1'
    zero_shot = joint or os.environ.get('R5_ZERO_SHOT') == '1'
    if zero_shot:
        flags += ' R5_ZERO_SHOT=1'
    if zero_shot or os.environ.get('R5_GRIP') == '1':
        flags += ' R5_GRIP=1'
    if zero_shot or os.environ.get('R5_PRECISION') == '1':
        flags += ' R5_PRECISION=1 R5_OVERVIEW='+base+'/runs/r5-precision-20261218/overview_v2.json'
    return flags


def trial_config(task, seed=None):
    suite = os.environ.get('R5_SUITE','december')
    if suite not in ('december','original16'):
        raise ValueError('Unknown R5_SUITE')
    full = suite == 'original16'
    if task not in (originals if full else tasks):
        raise ValueError('Invalid task for this suite')
    if seed is None:
        seed = int(os.environ.get('R5_DEV_SEED','0' if full else '73000'))
    if full and (seed != 0 or not os.environ.get('R5_STAGE')):
        raise ValueError('original16 requires seed 0 and an explicit general stage')
    if not full and not 73000 <= seed <= 73004:
        raise ValueError('Choose a development seed with an archived reset (73000-73004)')
    flags = policy_flags(seed)
    if os.environ.get('SH_HARNESS'):
        if os.environ['SH_HARNESS'] != 'shared-v1' or os.environ.get('R5_STAGE') != 'I':
            raise ValueError('Use SH_HARNESS=shared-v1 with R5_STAGE=I')
        flags += ' SH_HARNESS=shared-v1'
    if 'R5_MAX_DECISIONS' in os.environ or task == 'L3-02':
        decisions = int(os.environ.get('R5_MAX_DECISIONS', '120'))
        if decisions not in (60, 120):
            raise ValueError('R5_MAX_DECISIONS must be 60 or 120')
        flags += f' R5_MAX_DECISIONS={decisions}'
    if 'R5_POLICY_TURNS' in os.environ:
        flags += f' R5_POLICY_TURNS={policy_turns()}'
    if 'R5_POLICY_SECONDS' in os.environ:
        budget = int(os.environ['R5_POLICY_SECONDS'])
        if not 1 <= budget <= 4800:
            raise ValueError('Invalid R5_POLICY_SECONDS')
        flags += f' R5_POLICY_SECONDS={budget}'
    if full:
        if (os.environ.get('R5_CONTACT_PROFILE','stock')!='stock' or
                os.environ.get('R5_NUT_START','original')!='original'):
            raise ValueError('original16 does not accept development overrides')
        flags += ' R5_SUITE=original16 R5_CONTACT_PROFILE=stock R5_NUT_START=original'
    elif task=='L3-02':
        from simpleharness.r5_material import profile
        from simpleharness.r5_nut_start import start_profile
        flags += ' R5_CONTACT_PROFILE='+profile(task)+' R5_NUT_START='+start_profile(task)
    return seed, flags


def plan_cell(p, view, images, deadline, history, name, turn):
    """Buffer a whole Cell before sending anything to the simulator."""
    for attempt in range(2):
        packet = view
        if p.process is None and history:
            packet = dict(view, previous_cells=history,
                          resume='Python variables persist. Do not replay prior commands. Use the current observation.')
        if attempt:
            packet = dict(packet, retry='Previous reply discarded before execution. Return one short Cell only.')
        stream = p((json.dumps(packet), images), Event(), deadline)
        text = ''
        completed = None
        try:
            for part in stream:
                text += part
                if completed is None and '\n' in part and '# END_CELL' in text:
                    # A sentinel distinguishes a complete delimiter line from
                    # a marker inside a string or an unfinished comment.
                    source = cell_source(text + ' ')
                    if len(source) <= len(text) and source.endswith('\n'):
                        completed = source
                if completed and len(text) - len(completed) >= 512:
                    print(time.ctime(), name, turn, 'discarding excess output after END_CELL',
                          len(completed), len(text), flush=True)
                    return completed
            if monotonic() >= deadline:
                raise TimeoutError('planner timeout')
            return cell_source(text)
        except RuntimeError as exc:
            if str(exc) != 'model reply too large':
                raise
            print(time.ctime(), name, turn, str(exc), 'buffered', len(text), flush=True)
            if completed:
                return completed
            if attempt:
                raise
        finally:
            stream.close()


def trial(task, gpu, tag, *, seed=None):
    if not re.fullmatch('[a-z0-9-]+',tag):
        raise ValueError('invalid tag')
    seed, flags = trial_config(task, seed)
    max_turns = policy_turns()
    goal_check = os.environ.get('R5_GOAL_CHECK') == '1'
    instruction = None
    history = []
    d = root / f'{task}_{tag}'
    d.mkdir()
    print(time.ctime(),d.name,gpu,flush=True)
    p = None
    with (d/'ssh.log').open('wb') as log, (d/'turns.jsonl').open('x') as trace:
        (d/'settings.json').write_text(json.dumps(dict(task=task,tag=tag,seed=seed,flags=flags,
                                                      goal_check=GOAL_CHECK if goal_check else None)))
        cmd = f'cd {base} && {flags} bash tools/llm4robot/launch.sh {task} {tag} {gpu}'
        sim = subprocess.Popen(ssh+[cmd], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log)
        try:
            for turn, raw in enumerate(sim.stdout,1):
                req = json.loads(raw)
                assert turn <= max_turns and req['model']=='gpt-6.2-sol'
                obs = req['packet']
                if obs['turns_left'] != max_turns - turn + 1:
                    raise RuntimeError('R5 client and host disagree on the remaining turn budget')
                if p is None:
                    if goal_check:
                        instruction = obs['instruction']
                    if 'R5_GENERAL=1' in flags:
                        assert 'task' not in obs and obs['instruction']
                    else:
                        assert obs['task']==task
                    (d/'prompt.txt').write_text(req['prompt'])
                    p = planner(d,req['model'],req['prompt'])
                print(json.dumps(dict(turn=turn,observation=obs)),file=trace,flush=True)
                view = planner_view(obs, instruction)
                images = [png(b) for b in req['images']]
                deadline = monotonic()+max(2,obs['seconds_left']+1)
                try:
                    if goal_check:
                        code = plan_cell(p, view, images, deadline, history, d.name, turn)
                        history.append(code)
                    else:
                        code = ''.join(p((json.dumps(view),images),Event(),deadline))
                except TimeoutError:
                    break
                print(json.dumps(dict(turn=turn,code=code)),file=trace,flush=True)
                print(time.ctime(),task,turn,obs['state']['decisions'],obs['seconds_left'],flush=True)
                sim.stdin.write((json.dumps(dict(code=code))+'\n').encode())
                sim.stdin.flush()
        finally:
            sim.stdin.close()
            if p:
                p.close()
            rc=sim.wait(timeout=180)
    print(time.ctime(),d.name,'exit',rc,flush=True)
    if rc:
        raise RuntimeError(d.name)
    cmd = f'cd {base}/runs/eval/{d.name} && cat result.json'
    result = json.loads(subprocess.check_output(ssh+[cmd],timeout=45))
    (d/'result.json').write_text(json.dumps(result,indent=2))
    print(task,result['status'],result['success'],result['termination_reason'],flush=True)
    if result['status'] != 'finished' or result['evaluation_validity'] != 'valid':
        raise RuntimeError(d.name)


if __name__=='__main__':
    selected = sys.argv[2:] or (originals if os.environ.get('R5_SUITE')=='original16' else [])
    if not selected or len(set(selected)) != len(selected):
        raise SystemExit('Provide a nonempty list of unique tasks or select R5_SUITE=original16')
    for task in selected:
        trial_config(task)
    def queue(gpu):
        only = os.environ.get('R5_GPU')
        if only is not None and gpu != int(only):
            return
        for task in (selected if only is not None else selected[gpu::2]):
            trial(task,gpu,sys.argv[1])
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(queue, range(2)))
