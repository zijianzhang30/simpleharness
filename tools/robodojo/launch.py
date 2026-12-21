"""One native XPolicyLab evaluation, forwarding only policy traffic over SSH."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess as sp
import sys

root = Path.cwd()
project = root.parents[1]
shared = project.parent
bench = root/'bench'
xpl = bench/'XPolicyLab'
cfg = xpl/'policy/SimpleHarness/deploy.yml'
envs = shared/'pyrualean-baseline/envs'
gpu, task, seed, layout, tag = sys.argv[1:]
assert task in {p.stem for p in (bench/'task/RoboDojo/config').glob('*.yml')}
assert gpu in '01234567' and seed in ('0','1','2') and layout.isdigit() and tag.isalnum()
lock = (root/f'{socket.gethostname()}-{gpu}.lock').open('a')
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
name = f'{task}-{seed}-{layout}-{tag}'
out = root/'episodes'/name
out.mkdir(parents=True)
layout_path = f'Assets/Eval_Layout/RoboDojo/arx_x5/{seed}/{task}_{layout}.json'
digest = hashlib.sha256((bench/layout_path).read_bytes()).hexdigest()
(out/'xdg').mkdir(mode=0o700)
with socket.socket() as s:
    s.bind(('127.0.0.1',0))
    port = str(s.getsockname()[1])
env = os.environ.copy()
for k in ('EVAL_ENV_TYPE','ROBODOJO_USD_ASSET_PREFIX','ALL_PROXY','all_proxy','OPENAI_API_KEY','OPENAI_BASE_URL'):
    env.pop(k,None)
env.update(PATH=f"{shared}/pyrualean-agent-sol-20261203/bin:/root/miniconda3/bin:{env['PATH']}",
    PYTHONPATH=os.pathsep.join(map(str,(root,project,bench,xpl))), R5_REFERENCE=str(shared/'llm4robot-continual-20261206'),
    EVAL_NUM='1', SH_LAYOUT=layout, SH_ROOT=str(out), ROBODOJO_RUN_ID='sh-'+name,
    ROBODOJO_MAX_BASH_RETRIES='0', ROBODOJO_RECORD_VIDEO='0', PYTHONDONTWRITEBYTECODE='1',
    OMNI_KIT_ACCEPT_EULA='YES', ACCEPT_EULA='Y', OMNI_KIT_ALLOW_ROOT='1', XDG_RUNTIME_DIR=str(out/'xdg'),
    OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', HF_HUB_OFFLINE='1', HTTP_PROXY='', HTTPS_PROXY='',
    http_proxy='', https_proxy='', NO_PROXY='localhost,127.0.0.1,::1', no_proxy='localhost,127.0.0.1,::1')
rx,tx = os.dup(0),os.dup(1)
def stop(proc):
    if proc.poll() is None:
        os.killpg(proc.pid,signal.SIGTERM)
        try:
            proc.wait(12)
        except sp.TimeoutExpired:
            os.killpg(proc.pid,signal.SIGKILL)
            proc.wait()
def interrupt(*args):
    raise SystemExit(2)
signal.signal(signal.SIGHUP,interrupt)
signal.signal(signal.SIGTERM,interrupt)
server=sp.Popen([envs/'policy/bin/python','-Bu',xpl/'setup_policy_server.py','--config_path',cfg,
    '--overrides',f'port={port}',f'task_name={task}',f'seed={seed}'],cwd=cfg.parent,pass_fds=(rx,tx),
    env=dict(env,SH_RX=str(rx),SH_TX=str(tx),CUDA_VISIBLE_DEVICES=gpu),
    stdin=sp.DEVNULL,stdout=(out/'policy.log').open('wb'),stderr=sp.STDOUT,start_new_session=True)
try:
    sp.run(['bash',xpl/'utils/wait_for_policy_server.sh','localhost',port,str(server.pid),'Policy','120'],
           env=env,check=True,timeout=145,stdout=sys.stderr)
    client=sp.Popen(['bash',xpl/'utils/setup_env_client.sh',xpl/'utils',cfg,envs/'sim',port,'RoboDojo',task,
        'arx_x5','SimpleHarness','ckpt_name=no-checkpoint,action_type=joint',bench,seed,gpu,'localhost'],
        cwd=bench,env=env,stdin=sp.DEVNULL,stdout=(out/'native.log').open('wb'),stderr=sp.STDOUT,start_new_session=True)
    try:
        rc=client.wait(timeout=6500)
    finally:
        stop(client)
finally:
    stop(server)
paths=list((bench/'eval_result').glob(f'RoboDojo/{task}/SimpleHarness/arx_x5/*/sh-{name}/_result.json'))
assert len(paths)==1,(rc,paths)
native=json.loads(paths[0].read_text())
(out/'native.json').write_text(json.dumps(native,indent=2))
rows=list(native.get('details',{}).values())
if not rows and not (out/'observations.jsonl').exists():
    for path in paths[0].parent.glob('*.json'):
        if int(layout) in json.loads(path.read_text()).get('unstable_layout_ids',[]):
            print(json.dumps(dict(unstable=int(layout))),flush=True)
            sys.exit(0)
assert rc==0 and len(rows)==1 and rows[0]['layout_id']==int(layout), (rc,rows)
r=json.loads((out/'policy.json').read_text())
result=dict(r,task=task,seed=int(seed),layout=int(layout),layout_sha256=digest,tag=tag,
            success=rows[0]['success'],score=rows[0]['score'])
(out/'result.json').write_text(json.dumps(result,indent=2))
print(json.dumps(dict(result=result)),flush=True)
