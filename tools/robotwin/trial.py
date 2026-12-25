"""Run SimpleHarness against a separate RoboTwin host via its JSON stream."""
import base64
import hashlib
import json
import os
import shlex
from pathlib import Path
import subprocess
import sys
import time
from threading import Event

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'runs/llm4robot8-20261218'))
from client import planner
from simpleharness.core.worker import cell_source
from simpleharness.adapters.robotwin.ablation import condition
from simpleharness.adapters.robotwin.observations import check_image_order

MODEL = 'gpt-6-astra'
PROMPT = Path(__file__).with_name('prompt.txt').read_text()
SHARED = Path.cwd().name.startswith('robotwin-shared-')
PROFILE = os.environ.get('ROBOTWIN_PROFILE', 'shared-v1' if SHARED else 'baseline')
if PROFILE not in ('baseline','feedback','shared-v1') or (PROFILE=='shared-v1') != SHARED:
    raise ValueError('Unknown RoboTwin profile')
FEEDBACK = PROFILE in ('shared-v1','feedback')
if PROFILE == 'feedback':
    PROMPT = PROMPT.split('The worktop spans')[0] + 'Depth unavailable.\n\nf=robo.observe' + PROMPT.split('f=robo.observe', 1)[1]
    PROMPT += '\n' + Path(__file__).with_name('feedback.txt').read_text()
SIX = ('grab_roller', 'lift_pot', 'handover_block', 'handover_mic', 'place_bread_skillet', 'scan_object')


def write(file, data):
    tmp = file.with_suffix('.partial')
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False))
    tmp.replace(file)


def plan(p, packet, images, encoder):
    deadline = time.monotonic()+packet['remaining_s']
    stream = p((json.dumps(packet), images), Event(), deadline)
    text = ''
    try:
        for chunk in stream:
            text += chunk
            if len(text) >= 8192 and len(encoder.encode_ordinary(text)) > 8192:
                return "print('Reply exceeded 8192 tokens. Send a shorter Cell.')", 8192, 'excess'
    except RuntimeError as exc:
        if str(exc) not in ('unexpected extra planner output', 'model reply too large'):
            raise
        return "print('Invalid reply discarded. One plain Python Cell only.')", 0, 'invalid'
    finally:
        stream.close()
    # A short Unicode string can exceed the token budget before the streaming check.
    tokens = len(encoder.encode_ordinary(text))
    if tokens > 8192:
        return "print('Reply exceeded 8192 tokens. Send a shorter Cell.')", 8192, 'excess'
    code = text.strip()
    if code.startswith('```') and code.endswith('```'):
        code = code.partition('\n')[2][:-3]
    return cell_source(code).strip(), tokens, 'reply'


def validate(r, job, tag):
    if SHARED:
        from experiments.campaign import validate_shared
        validate_shared('robotwin',r,group=condition(Path.cwd().name))
    elif r.get('harness_version'):
        raise ValueError('Shared results belong in a separate campaign')
    if not (r['task'] == job['task'] and r['seed'] == job['seed'] and r['tag'] == tag
            and r['scene'] == 'demo_randomized' and r['split'] == 'learn'
            and r['instruction_from'] == "the task's seen descriptions"
            and r['step_limit'] == r['horizon'] == job['limit']
            and r['cameras'] == ['head','left_wrist','right_wrist']
            and r['depth'] is False and r['skill'] is False and r['budget_s'] == 7200
            and r['replies'] == 40 and 0 <= r['step'] <= r['horizon'] and 1 <= r['turns'] <= 40
            and type(r['success']) is bool and r['success'] == (r['reason']=='native_success')
            and r['reason'] in ('finish','native_success','step_limit','reply_limit','time_limit')
            and r['simulator_sha256'] == job['simulator_sha256']):
        raise ValueError('Inconsistent simulator receipt')


def run(folder, job, slot, attempt):
    if SHARED:
        from experiments.campaign import campaign
        expected = campaign(folder,'robotwin')
        if (folder/'pause').exists():
            raise SystemExit('Campaign paused')
    tag = f"sh30a{attempt}"
    name = f"{job['task']}-{job['seed']}-{tag}"
    d = folder/name
    host = json.loads((folder/'hosts.local.json').read_text())[int(slot>=8)]
    gpu = slot % 8
    ssh = ['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15','-o','ServerAliveInterval=20',
           '-o','StrictHostKeyChecking=yes','-o','UserKnownHostsFile='+host['known_hosts'],
           '-p',str(host['port']),host['host']]
    cmd = f"cd {host['base']} && bash tools/robotwin/launch.sh {gpu} {job['task']} {job['seed']} {tag}"
    if SHARED:
        probe = f"cd {shlex.quote(host['base'])} && python -B -m experiments.campaign check {folder.name}"
        if json.loads(subprocess.check_output(ssh+[probe],timeout=70)) != expected:
            raise ValueError('Remote RoboTwin policy mismatch')
        if (folder/'pause').exists():
            raise SystemExit('Campaign paused')
        cmd += ' shared-v1 '+folder.name
    elif FEEDBACK:
        cmd += ' feedback'
    import tiktoken
    encoder = tiktoken.get_encoding('o200k_base')
    d.mkdir()
    write(d/'settings.json',dict(job, slot=slot, model=MODEL, effort='high', skill=False, depth=False,
                                 feedback=FEEDBACK, coordination=condition(folder.name) if SHARED else None, started=time.time(), output_limit=8192, prompt_sha256=hashlib.sha256(PROMPT.encode()).hexdigest()))
    p = planner(d, MODEL, PROMPT)
    result = None
    with (d/'ssh.log').open('wb') as err, (d/'turns.jsonl').open('x') as trace:
        sim = subprocess.Popen(ssh+[cmd], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err)
        try:
            for raw in sim.stdout:
                message = json.loads(raw)
                if 'result' in message:
                    result = message['result']
                    break
                packet = message['packet']
                check_image_order(packet, len(message['images']), SHARED)
                if packet['turn'] > 40:
                    raise ValueError('Unexpected simulation message')
                pngs = [base64.b64decode(item) for item in message['images']]
                if SHARED and packet['turn']==1:
                    if hashlib.sha256(packet['api'].encode()).hexdigest()!=expected['guide_sha256']:
                        raise ValueError('Wrong policy guide')
                    write(d/'initial.json',dict(instruction=packet['instruction'],state=packet['state'],
                                                 png=[hashlib.sha256(img).hexdigest() for img in pngs]))
                print(time.ctime(),name,packet['turn'],packet['state']['step'],flush=True)
                try:
                    code, tokens, kind = plan(p, packet, pngs, encoder)
                except TimeoutError:
                    continue
                print(json.dumps(dict(packet=packet, code=code, tokens=tokens, kind=kind)),file=trace,flush=True)
                try:
                    sim.stdin.write((json.dumps(dict(code=code))+'\n').encode())
                    sim.stdin.flush()
                except BrokenPipeError:
                    break
        finally:
            p.close()
            try:
                sim.stdin.close()
            except BrokenPipeError:
                pass
            print('exit',sim.wait(timeout=120),flush=True)
    if result is None:
        # launch.sh owns one remote episode directory per profile, even for a local subset.
        remote_run = folder.name if SHARED else ('robotwin-feedback-20261220' if FEEDBACK else 'robotwin30-20261220')
        result = json.loads(subprocess.check_output(ssh+[f"cd {host['base']}/runs/{remote_run}/episodes/{name} && cat result.json"],timeout=45))
    if result.get('feedback', False) != FEEDBACK:
        raise ValueError('Unexpected feedback profile')
    validate(result,job,tag)
    write(d/'result.json',result)
    print('native result',result['success'],result['reason'],flush=True)


if __name__=='__main__':
    folder = Path.cwd()
    index, slot, attempt = map(int,sys.argv[1:])
    run(folder, json.loads((folder/'manifest.json').read_bytes())[index], slot, attempt)
