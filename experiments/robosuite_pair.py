"""Freeze and evaluate a matched SimpleHarness / HexaShell robosuite port."""
import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
LAB=Path(os.environ.get('SIMPLEHARNESS_LAB',Path.cwd().parent/'libero-cross-task-scaling-20261204')).resolve()
_sibling_python=Path(__file__).resolve().parents[2]/'openpi/.venv/bin/python'
PY=Path(os.environ.get('ROBOSUITE_PYTHON',_sibling_python if _sibling_python.is_file() else sys.executable))
TASKS=('TwoArmLift','TwoArmHandover','TwoArmPegInHole','TwoArmTransport')
METHODS=('simpleharness','hexashell')


def put(file,obj):
    tmp=file.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False))
    tmp.replace(file)


def read(file): return json.loads(file.read_text())


def digest_tree(folder):
    h=hashlib.sha256()
    for p in sorted(folder.rglob('*')):
        if p.is_file() and '__pycache__' not in p.parts and p.suffix not in ('.pyc','.pyo'):
            h.update(str(p.relative_to(folder)).encode()+b'\0'+p.read_bytes())
    return h.hexdigest()


def prepare(folder,fast=False):
    folder.mkdir(parents=True,exist_ok=False)
    frozen=folder/'source'
    hexa=LAB/'task-skill-pilot-20261204/hexashell'
    ignore=shutil.ignore_patterns('__pycache__','*.pyc')
    shutil.copytree(ROOT/'simpleharness',frozen/'simpleharness',ignore=ignore)
    (frozen/'experiments').mkdir()
    shutil.copy2(__file__,frozen/'experiments/robosuite_pair.py')
    for sub in ('hexashell','prompts'):
        shutil.copytree(hexa/sub,frozen/'upstream'/sub,ignore=ignore)
    orig=digest_tree(frozen/'upstream/hexashell')
    port=frozen/'simpleharness/adapters/robosuite'
    shutil.copy2(port/'proxy.py',frozen/'upstream/hexashell/benches/robosuite_proxy.py')
    folder_prompt=frozen/'upstream/prompts/robosuite'
    folder_prompt.mkdir()
    sys.path.insert(0,str(ROOT))
    # Import the guide as a literal from its source without importing MuJoCo during freeze.
    import ast
    module=ast.parse((port/'policy.py').read_text())
    guide=next(ast.literal_eval(n.value) for n in module.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='GUIDE' for t in n.targets))
    text="You control two Panda arms in robosuite. Use the python tool for each Cell; robot, np and math persist. Use the finish tool to end the episode. robot.look() attaches the current views. Check measured feedback and reobserve after motion.\n\n"+guide.replace('R.','robot.')
    (folder_prompt/'01_world_and_api.md').write_text(text)
    worker=Path(os.environ.get('SIMPLEHARNESS_LOCAL_WORKER',ROOT/'runs/libero-pro-carry-replan4-20261226li/local_worker.py'))
    shutil.copy2(worker,frozen/'local_worker.py')
    transport=(LAB/'simpleharness-hex-sol62-passive16-20261216/episode_codex_transport.py').read_text()
    old="if (model, reasoning_effort) != ('gpt-6.2-sol', 'high'):"
    if transport.count(old)!=1: raise RuntimeError('Unexpected historical model bridge version.')
    (frozen/'paired_transport.py').write_text(transport.replace(old,"if (model, reasoning_effort) != ('gpt-6-astra', 'high'):"))
    put(folder/'protocol.json',dict(tasks=TASKS,seeds=[0,1],methods=METHODS,version='1.5.2',
        model='gpt-6-astra',effort='high',service='priority' if fast else 'standard',skill=False,cameras=['head','arm0','arm1'],
        depth=False,steps=1000,replies=40,seconds=7200,configuration='two opposed Panda robots',
        interface='Shared calibrated RGB and native world-frame OSC_POSE movement API on both original policy loops',
        start_images='Identical saved seed images after raw GPU render comparison (maximum 2 levels, at most 0.2% channels; exact layout, calibrated cameras and native depth).',
        upstream_original_sha256=orig,source_sha256=digest_tree(frozen)))


def load_paths(folder):
    frozen=folder/'source'
    sys.path.insert(0,str(LAB))
    import baseline
    sys.path[:0]=[str(frozen),str(frozen/'upstream'),*[str(p) for p in baseline.PYPATH]]
    return frozen


def one(args):
    folder=args.folder.resolve()
    frozen=load_paths(folder)
    if digest_tree(frozen)!=read(folder/'protocol.json')['source_sha256']:
        raise RuntimeError('Frozen source changed.')
    from simpleharness.adapters.robosuite.environment import Native
    from simpleharness.adapters.robosuite import hexa,policy
    out=args.output.resolve()
    out.mkdir(parents=True,exist_ok=False)
    layout=folder/'layouts'/f'{args.task}-s{args.seed}'
    protocol=read(folder/'protocol.json')
    fast=protocol['service']=='priority'
    sim=Native(args.task,args.seed,out,layout=layout if args.command=='one' else None)
    try:
        if args.command=='layout':
            return
        if args.method=='hexashell':
            reason,turns=hexa.run(sim,LAB,check=args.check,fast=fast)
        else:
            import local_worker
            reason,turns=policy.run(sim,LAB,local_worker.spawn,check=args.check,fast=fast)
        if not 1<=turns<=40 or not 0<=sim.step<=1000 or sim.passed!=bool(sim.env._check_success()):
            raise RuntimeError('Native verdict does not match receipt.')
        service=read(out/'model-service.json')['service_tier'] if not args.check else None
        if not args.check and fast and service!='priority':
            raise RuntimeError('Missing priority confirmation from model gateway.')
        put(out/'receipt.json',dict(**sim.reset,success=sim.passed,method=args.method,check=args.check,
            model=None if args.check else policy.MODEL,effort='high',skill=False,step=sim.step,turns=turns,
            reason=reason,service=protocol['service'],observed_service_tier=service,source_sha256=protocol['source_sha256']))
    finally:
        sim.close()


def runs(folder,task,seed,method,check):
    group='preflight' if check else 'episodes'
    return sorted(p for p in (folder/group).glob(f'{task}-s{seed}-{method}-a*') if p.is_dir())


def receipt(folder,task,seed,method,check=False):
    valid=[p for p in runs(folder,task,seed,method,check) if (p/'receipt.json').is_file()]
    if len(valid)>1: raise RuntimeError('More than one valid result for a slot')
    return read(valid[0]/'receipt.json') if valid else None


def dispatch(folder,task,seed,method,gpu,check):
    if receipt(folder,task,seed,method,check): return
    group=folder/('preflight' if check else 'episodes')
    group.mkdir(exist_ok=True)
    prefix=f'{task}-s{seed}-{method}-a'
    # A failed setup can leave only its log. Reserve both directory and log numbers.
    suffixes=[p.name[len(prefix):].removesuffix('.log') for p in group.glob(prefix+'*')]
    attempt=max((int(s) for s in suffixes if s.isdecimal()),default=0)+1
    out=group/f'{prefix}{attempt:02d}'
    cmd=[str(PY),'-Bu',str(folder/'source/experiments/robosuite_pair.py'),'one',str(folder),'--task',task,
         '--method',method,'--seed',str(seed),'--output',str(out)]
    if check: cmd.append('--check')
    env=dict(os.environ,MUJOCO_GL='egl',PYOPENGL_PLATFORM='egl',MUJOCO_EGL_DEVICE_ID=str(gpu),
             OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',PYTHONHASHSEED='0')
    with (group/(out.name+'.log')).open('xb') as log:
        result=subprocess.run(cmd,env=env,stdout=log,stderr=log,timeout=7500)
    if result.returncode or not (out/'receipt.json').is_file():
        raise RuntimeError('Inspect '+str(group/(out.name+'.log')))


def match(a,b):
    keys=('task','seed','robots','configuration','initial_sha256','images_sha256','depth_sha256','camera_sha256','horizon',
          'frequency','action_dimension','has_gripper','cameras','model','effort','skill','check','source_sha256')
    return all(a[k]==b[k] for k in keys) and all(a.get(k)==b.get(k) for k in ('service','observed_service_tier'))


def summary(folder):
    protocol=read(folder/'protocol.json')
    records=[]
    for seed in protocol['seeds']:
        for task in TASKS:
            a,b=[receipt(folder,task,seed,m) for m in METHODS]
            records.append(dict(task=task,seed=seed,paired=bool(a and b and match(a,b)),
                                mismatch=bool(a and b and not match(a,b)),simpleharness=a,hexashell=b))
    put(folder/'paired.json',records)
    return records


def campaign(args):
    import fcntl
    folder=args.folder.resolve()
    if args.model_route:
        from experiments.dojo_batch import planner_route
        route=planner_route(args.model_route)
        if not route:
            raise RuntimeError('Requested model route unavailable. Check the existing campaign proxy.')
        os.environ.update(route)
        os.environ.update(NO_PROXY='127.0.0.1,localhost',no_proxy='127.0.0.1,localhost')
    protocol=read(folder/'protocol.json')
    gpus=[int(s) for s in args.gpus.split(',')]
    with (folder/'queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        def parallel(jobs):
            errors=[]
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(gpus)) as pool:
                futures=[pool.submit(dispatch,folder,*j) for j in jobs]
                for f in concurrent.futures.as_completed(futures):
                    try: f.result()
                    except Exception as exc: errors.append(str(exc))
                    summary(folder)
            if errors: raise RuntimeError('; '.join(errors))
        def make_layout(task,seed,gpu):
            out=folder/'layouts'/f'{task}-s{seed}'
            if (out/'reset.json').is_file(): return
            env=dict(os.environ,MUJOCO_GL='egl',PYOPENGL_PLATFORM='egl',MUJOCO_EGL_DEVICE_ID=str(gpu),
                     OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONHASHSEED='0')
            out.parent.mkdir(exist_ok=True)
            cmd=[str(PY),'-Bu',str(folder/'source/experiments/robosuite_pair.py'),'layout',str(folder),'--task',task,'--seed',str(seed),'--output',str(out)]
            with (out.parent/(out.name+'.log')).open('wb') as log:
                subprocess.run(cmd,env=env,stdout=log,stderr=log,check=True,timeout=240)
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(gpus)) as pool:
            layouts=[pool.submit(make_layout,t,seed,gpus[(4*n+i)%len(gpus)])
                     for n,seed in enumerate(protocol['seeds']) for i,t in enumerate(TASKS)]
            for job in layouts: job.result()
        for seed in protocol['seeds']:
            if seed==protocol['seeds'][0]:
                parallel([(t,seed,m,gpus[(2*i+j)%len(gpus)],True) for i,t in enumerate(TASKS) for j,m in enumerate(METHODS)])
                for t in TASKS:
                    if not match(*(receipt(folder,t,seed,m,True) for m in METHODS)):
                        raise RuntimeError('Preflight initial-state mismatch for '+t)
                if args.check_only: return
            parallel([(t,seed,m,gpus[(2*i+j)%len(gpus)],False) for i,t in enumerate(TASKS) for j,m in enumerate(METHODS)])
            if any(r['mismatch'] for r in summary(folder)):
                raise RuntimeError('Exclude unmatched initial states')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('command',choices=['prepare','one','layout','campaign','summary'])
    parser.add_argument('folder',type=Path)
    parser.add_argument('--task',choices=TASKS)
    parser.add_argument('--method',choices=METHODS)
    parser.add_argument('--seed',type=int)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--fast',action='store_true',help='Freeze a priority service tier campaign.')
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--check-only',action='store_true')
    parser.add_argument('--gpus',default='0,1,2,3,4,5,6,7')
    parser.add_argument('--model-route',type=Path,help='Use a reachable local model proxy configured for this existing campaign.')
    args=parser.parse_args()
    if args.command=='prepare': prepare(args.folder,fast=args.fast)
    elif args.command in ('one','layout'): one(args)
    elif args.command=='summary': summary(args.folder)
    else: campaign(args)
