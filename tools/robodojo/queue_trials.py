"""One job per GPU. Preserve scored trials and isolate unresolved interruptions."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
from statistics import mean
import subprocess as sp
import sys
import time

from trial import HASH, MODEL, save, ssh, validate

TRIAL=Path(__file__).with_name('trial.py').resolve()


def alive(pid):
    try:
        return Path(f'/proc/{pid}/stat').read_text().split(') ')[1][0] not in 'XZ'
    except FileNotFoundError:
        return False


def report(rows):
    save(Path('status.json'),rows)
    counts=Counter(r['state'] for r in rows)
    scored=[r for r in rows if r['state']=='valid']
    buckets={}
    for j in rows:
        buckets.setdefault(j['dimension'],{}).setdefault(j['base_task'],[])
    for r in scored:
        buckets[r['dimension']][r['base_task']].append(r)
    lines=['# RoboDojo · SimpleHarness · seed 0', '',time.strftime('%Y-%m-%d %H:%M:%S %Z'),
           f"已评 {len(scored)}/340 轮，通过 {sum(r['success'] for r in scored)} 轮。"
           f"运行 {counts['running']}，就绪 {counts['pending']}，等待资产 {counts['assets']}，待核查 {counts['review']}。",
           '', 'GPT-6-Astra xhigh · 3 路 RGB · 无任务 Skill · 每轮最多 100 次回复、5400 秒',
           '', '| 维度 | 任务 | 通过 / 已评 | 平均进度 |','|---|---|---:|---:|']
    for dim,tasks in buckets.items():
        for t,group in tasks.items():
            s=sum(r['success'] for r in group)
            progress=f"{100*mean(r['score'] for r in group):.1f}" if group else '—'
            lines.append(f'| {dim} | {t} | {s}/{len(group)} | {progress} |')
    if len(scored)==340:
        for field,title in [('success','成功率 (%)'),('score','进度分')]:
            avg=mean(mean(mean(r[field] for r in group) for group in tasks.values()) for tasks in buckets.values())
            lines.append(f'\n四维度等权{title}为 {avg*100:.2f}。')
    lines.extend(['','[逐轮核验](status.json) · [首批清单](manifest.json)'])
    Path('report.tmp').write_text('\n'.join(lines)+'\n')
    Path('report.tmp').replace('report.md')


def process(j,ready,interruptions=None):
    interruptions = interruptions or {}
    job=j.copy()
    for repl in (False,True):
        path=f"Assets/Eval_Layout/RoboDojo/arx_x5/{job['seed']}/{job['task']}_{job['layout']}.json"
        if repl:
            if path not in ready:
                return dict(job,state='review')
            job['layout_sha256']=ready[path]
        prefix=f"{job['task']}-{job['seed']}-{job['layout']}-"
        attempts = 2
        while prefix+f'a{attempts}' in interruptions:
            attempts += 1
        for n in range(1,attempts+1):
            tag=f'a{n}'
            run=prefix+tag
            d=Path(run)
            result=d/'result.json'
            if result.exists():
                r=json.loads(result.read_text())
                try:
                    validate(r,job,tag)
                    settings=json.loads((d/'settings.json').read_text())
                    if (settings['prompt_sha256']!=HASH or settings['model']!=MODEL or settings['effort']!='xhigh'
                            or len((d/'turns.jsonl').read_text().splitlines())!=r['turns']):
                        raise ValueError('Unexpected model, prompt or turn count')
                except (AssertionError,KeyError,TypeError,ValueError,OSError):
                    return dict(job,state='review',run=run)
                return dict(job,state='valid',run=run,success=r['success'],score=r['score'],
                            steps=r['verdict']['step'],reason=r['reason'],turns=r['turns'])
            if (d/'unstable.json').exists() and not repl:
                job.update(original_layout=j['layout'],layout=j['layout']+20)
                break
            # One fresh attempt after manual verification of an interrupted trial.
            if run in interruptions and d.is_dir():
                audit = interruptions[run]
                if (audit.get('replacement',prefix+f'a{n+1}') == prefix+f'a{n+1}'
                        and audit['layout_sha256'] == job['layout_sha256']
                        and audit['reason'] and (d/'turns.jsonl').is_file()
                        and len((d/'turns.jsonl').read_text().splitlines()) == audit['responses']):
                    continue
                return dict(job,state='review',run=run)
            if (d/'requested').exists():
                # A transport interruption before the first Cell consumes no robot actions.
                trace=d/'turns.jsonl'
                if (trace.is_file() and not trace.stat().st_size
                        and ('planner turn failed' in Path(run+'.log').read_text()
                             or (d/'transport-disconnected').exists())):
                    continue
                return dict(job,state='review',run=run)
            if not Path(run+'.log').exists() and not d.exists():
                state='pending' if ready.get(path)==job['layout_sha256'] else 'assets'
                return dict(job,state=state,run=run,tag=tag)
        else:
            return dict(job,state='review',run=run)
    return dict(job,state='review')


def probe(slot):
    cli,root=ssh(slot)
    try:
        data=json.loads(sp.check_output(cli+[f'cd {root} && cat ready.json'],timeout=28))
        if isinstance(data,dict):
            return data
    except (sp.SubprocessError,ValueError,OSError) as e:
        print(time.ctime(),'offline',slot,str(e),flush=True)
    return None


def main():
    lock=Path('scheduler.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    jobs=json.loads(Path('manifest.json').read_text())
    assert len(jobs)==len({(j['task'],j['layout']) for j in jobs})==340 and all(j['seed']==0 for j in jobs)
    state=Path('active.json')
    active=json.loads(state.read_text()) if state.exists() else {}
    audit=Path('interruptions.json')
    interruptions=json.loads(audit.read_text()) if audit.exists() else {}
    ready={}
    online=set()
    refresh=0
    while True:
        if time.monotonic()>=refresh:
            online.clear()
            with ThreadPoolExecutor(2) as pool:
                for first,data in zip((0,8),pool.map(probe,(0,8))):
                    if data is not None:
                        online.update(range(first,8 if first==0 else 10))
                        ready=data
            if online:
                save(Path('ready.json'),ready)
            save(Path('availability.json'),dict(time=time.time(),slots=sorted(online)))
            refresh=time.monotonic()+60
        while True:
            try:
                if not os.waitpid(-1,os.WNOHANG)[0]:break
            except ChildProcessError:
                break
        for k,v in list(active.items()):
            if alive(v['pid']):
                continue
            del active[k]
            run=Path(v['run'])
            if not (run/'result.json').exists() and not (run/'unstable.json').exists():
                # Check connectivity again before assigning more work to this host.
                online.difference_update(range(8) if v['slot']<8 else (8,9))
                refresh=0
        free=sorted(online-{v['slot'] for v in active.values()})
        rows=[dict(j,state='running',**active[str(i)]) if str(i) in active else process(j,ready,interruptions)
              for i,j in enumerate(jobs)]
        # Dispatch audited replacements first without changing manifest indices.
        replacements={v.get('replacement') for v in interruptions.values()}
        for i,r in sorted(enumerate(rows),key=lambda item:item[1].get('run') not in replacements):
            if not free or Path('pause').exists():break
            if r['state']!='pending':continue
            slot=free.pop(0)
            with Path(r['run']+'.log').open('x') as log:
                p=sp.Popen([sys.executable,'-Bu',str(TRIAL),str(i),str(slot),r['tag'],str(r['layout']),r['layout_sha256']],
                          stdout=log,stderr=sp.STDOUT,stdin=sp.DEVNULL,start_new_session=True)
            v=dict(slot=slot,pid=p.pid,run=r['run'],actual_layout=r['layout'])
            active[str(i)]=v
            r.update(state='running',**v)
            save(state,active)
            print(time.ctime(),v,flush=True)
        save(state,active)
        report(rows)
        if not active and all(r['state'] in ('valid','review') for r in rows):break
        time.sleep(12)


if __name__=='__main__':
    main()
