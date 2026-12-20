"""Run both independent attempts, then conditionally run the release."""
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from time import sleep, ctime
import traceback

here = Path(__file__).resolve().parent
client = here.parent/'llm4robot8-20261218'
sys.path.insert(0, str(client))
import batch

# Run only after a finalized client result. The native worker cannot see this output.
audit = r"""from pathlib import Path
import json,sys,runpy,hashlib
from simpleharness.r5_ablation import modules
from tools.llm4robot.score_one_turn import evaluate
runs=Path.cwd()/'runs'
here=runs/'r5-retry-20261219'
out=here/'videos'
out.mkdir(exist_ok=True)
tag=sys.argv[1]
d=runs/'eval'/tag
r=runpy.run_path(str(runs/'llm4robot8-20261218/audit.py'))['score'](d)
r['trace']=runpy.run_path(str(runs/'llm4robot8-20261218/trace.py'))['trace'](d)
r['generation']=g=json.loads((d/'generation.json').read_text())
assert g['runtime']=='simpleharness' and g['status']=='finished' and g['zero_shot'] and not g['task_guidance']
assert g['ablation']=='I' and g['worker_modules']==modules('I')
r['seed']=json.loads((d/'effective_config.json').read_text())['runtime']['seed']
r['hashes']={k:hashlib.sha256((d/k).read_bytes()).hexdigest() for k in ('result.json','cells.jsonl','episode.jsonl','generation.json')}
moves=[e['transition'] for e in map(json.loads,(d/'cells.jsonl').open()) if 'transition' in e]
assert len(moves)==r['decisions']
for t,s in zip(moves,r['trace']):
 s['tracking']=t.get('tracking',{})
if tag.startswith('L3-02'):
 r['one_turn']=evaluate(d)
 r['dual_samples']=sum(t.get('dual_ticks',0) for t in r['trace'])
 print(r['one_turn'],r['dual_samples'])
else:
 n=0
 for e in map(json.loads,(d/'episode.jsonl').open()):
  if e['event']=='decision': n=e['step']
  if e['event']=='physics' and n:
   c=(e.get('evaluation') or {}).get('metrics',{}).get('criteria')
   if c: r['trace'][n-1]['angles']=c['signed_rotation_deg']
 r['peak_deg']=max((t.get('peak',0.) for t in r['trace']),default=0)
 print(r['peak_deg'],r['criteria']['books_in_target'])
(here/(tag+'.json')).write_text(json.dumps(r,indent=2,allow_nan=False))
p=runs/'r5-objects-20261219/videos/export.py'
ns=dict(__file__=str(p),__name__='offline')
sys.argv=[str(p),str(runs/'eval'),'/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc']
exec(compile(p.read_text().replace('LLM4Robot   /   E 组','LLM4Robot   /   I 组'),str(p),'exec'),ns)
ns.update(here=out,data={tag:r})
ns['run'](tag,tag)
"""


def read(path):
    return json.loads(path.read_bytes())


def receipt(task, tag):
    d = client/f'{task}_{tag}'
    if (d/'DIAGNOSTIC.txt').exists():
        raise ValueError('Diagnostic excluded')
    r = read(d/'result.json')
    if (r['task_id'] != task or r['status'] != 'finished' or not r['task_evaluated']
            or r['evaluation_validity'] != 'valid' or type(r['success']) is not bool):
        raise ValueError(d.name)
    return r


def export(name):
    cmd = (f'cd {batch.base} && PATH="$PWD/runs/r5-one-turn/bin:$PATH" '
           f'python -B - {shlex.quote(name)}')
    subprocess.run(batch.ssh+[cmd], input=audit.encode(), timeout=360, check=True)
    files = [f'{name}.json',f'videos/{name}.json',f'videos/{name}.mp4']
    src = f'{batch.ssh[-1]}:{batch.base}/runs/{here.name}/./'
    subprocess.run(['rsync','-azR','-e',shlex.join(batch.ssh[:-1]),
                    *[src+f for f in files],str(here)+'/'],timeout=180,check=True)
    subprocess.run(['ffmpeg','-nostdin','-v','error','-xerror','-i',str(here/files[2]),
                    '-f','null','-'],check=True,timeout=120)


def run_trial(task, gpu, base_tag, seed):
    for tag in (base_tag, base_tag+'-retry'):
        name=f'{task}_{tag}'
        path=client/name
        try:
            if not path.exists():
                batch.trial(task,gpu,tag,seed=seed)
            meta=read(path/'settings.json')
            if (meta['seed'] != seed or meta.get('goal_check') != batch.GOAL_CHECK
                    or meta['flags'] != batch.trial_config(task,seed)[1]):
                raise ValueError(name)
            return name, receipt(task,tag)
        except Exception:
            print(ctime(), 'Infrastructure issue', name, flush=True)
            traceback.print_exc()
            if tag == base_tag:
                sleep(15)
    return None, None


def target(gpu, task, seeds=(73001,73002), prefix='restart20'):
    for seed in seeds:
        name,r=run_trial(task,gpu,f'{prefix}-{seed}',seed)
        if r is None:
            continue
        print('Native verdict',name,r['success'],r['termination_reason'],flush=True)
        for attempt in range(2):
            try:
                export(name)
                break
            except (subprocess.SubprocessError,OSError) as exc:
                print('Export issue',name,type(exc).__name__,flush=True)
                if attempt==0: sleep(10)
        if r['success']:
            return name
    return None


def nut_round(prefix, seeds):
    with ThreadPoolExecutor(2) as pool:
        runs = [pool.submit(target, gpu, 'L3-02', (seed,), prefix)
                for gpu, seed in enumerate(seeds)]
        names = [run.result() for run in runs]
    return next((name for name in names if name), None)


def main():
    os.environ.update(R5_STAGE='I',R5_GOAL_CHECK='1',R5_POLICY_SECONDS='4800',
                      R5_CONTACT_PROFILE='studmax',
                      R5_NUT_START='one_turn',R5_SUITE='december')
    if sys.argv[1:] in (['--retry-nut'], ['--remaining-nut']):
        if not receipt('L3-03','restart20-73002')['success']:
            raise ValueError('Expected a successful book run')
        prefix = f'long{batch.policy_turns()}'
        if sys.argv[1] == '--remaining-nut':
            for seed in (73003, 73002):
                tag = f'{prefix}-{seed}'
                if (client/f'L3-02_{tag}-retry').exists():
                    tag += '-retry'
                if receipt('L3-02', tag)['success']:
                    return
            nut = nut_round(prefix, (73001, 73004)) or nut_round(prefix, (73000,))
        else:
            nut = nut_round(prefix, (73003, 73002))
        passed = ['L3-03_restart20-73002', nut]
    else:
        with ThreadPoolExecutor(2) as pool:
            passed=list(pool.map(target,[0,1],['L3-03','L3-02']))
    print('Passed development runs',passed,flush=True)
    if not all(passed):
        print('Full suite pending. Both tasks need autonomous native success.',flush=True)
        return
    os.environ.pop('R5_POLICY_TURNS', None)
    os.environ.update(R5_DEV_SEED='0',R5_SUITE='original16',
                      R5_CONTACT_PROFILE='stock',R5_NUT_START='original')
    results={}
    def queue(gpu):
        for task in batch.originals[gpu::2]:
            name,r=run_trial(task,gpu,'orig16after01',0)
            results[task]=r['success'] if r else None
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(queue,[0,1]))
    (here/'original16.json').write_text(json.dumps(results,indent=2))
    print('Originals',results,flush=True)


if __name__=='__main__':
    main()
