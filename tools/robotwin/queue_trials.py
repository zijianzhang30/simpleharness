"""One trial per physical GPU. Score only verified receipts and never retry a scored failure."""
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from trial import MODEL, PROMPT, FEEDBACK, SHARED, validate, write

TRIAL = Path(__file__).resolve().with_name('trial.py')


def live(pid):
    try:
        return Path(f'/proc/{pid}/stat').read_text().split(') ')[1][0] not in 'XZ'
    except (FileNotFoundError, ProcessLookupError):
        return False


def name(job, n):
    return f"{job['task']}-{job['seed']}-sh30a{n}"


def checked(job, n):
    path = Path(name(job,n))
    if not (path/'result.json').exists():
        return None
    r = json.loads((path/'result.json').read_bytes())
    validate(r,job,f'sh30a{n}')
    settings = json.loads((path/'settings.json').read_bytes())
    if SHARED and (settings.get('prompt_sha256') != hashlib.sha256(PROMPT.encode()).hexdigest()
                   or settings.get('output_limit') != 8192):
        raise ValueError('Unexpected shared prompt or reply limit')
    if settings['model'] != MODEL or settings['effort'] != 'high' or settings['skill'] or settings['depth']:
        raise ValueError('Wrong model or conditions')
    if settings.get('feedback', False) != FEEDBACK or r.get('feedback', False) != FEEDBACK:
        raise ValueError('Unexpected feedback profile')
    return r


def report(rows):
    write(Path('status.json'),rows)
    tasks = len({row['task'] for row in rows})
    done = sum(row['state'] == 'valid' for row in rows)
    passed = sum(row.get('success', False) for row in rows)
    score = f'，原生通过 {passed}/{done}（{passed/done:.1%}）' if done else ''
    lines = [f'# SimpleHarness · RoboTwin 2.0 · {tasks} 题 {len(rows)} 轮', '',
             time.strftime('%Y-%m-%d %H:%M:%S %Z')+f' 更新。已评 {done}/{len(rows)} 轮{score}。',
             '', '随机化场景 · 已见指令 · GPT-6-Astra high · 三路 RGB · 无任务 Skill',
             '', '| 任务 | 已通过 / 已评 | 运行中 | 排队 | 待核查 | 种子 |','|---|---|---|---|---|---|']
    if SHARED:
        lines[5:5] = ['', 'SimpleHarness shared-v1 独立评测，使用仿真相机参数。']
    elif FEEDBACK:
        lines[5:5] = ['', '通用感知及双臂反馈复测。使用仿真相机参数。样本包含先前的失败初态与成功对照，不并入基线。']
    if FEEDBACK and Path('previous.json').exists():
        from matched import update
        update(rows)
        lines[7:7] = ['', '[查看同初态的新旧对比](matched.md)']
    if len(rows) == 500 and Path('pilot-report.md').exists():
        lines[5:5] = ['', '含[先导评测的 30 轮](pilot-report.md)。本次新增 470 轮，运行中和待核查的轮次暂不计分。']
    for t in dict.fromkeys([v['task'] for v in rows]+['总计']):
        group = [v for v in rows if t=='总计' or v['task']==t]
        c = Counter(r['state'] for r in group)
        success = sum(r.get('success',False) for r in group)
        seeds = ' '.join(str(r['seed']) for r in group) if t!='总计' else ''
        score = f"{success}/{c['valid']}" if c['valid'] else '待评'
        lines.append(f"| {t} | {score} | {c['running']} | {c['pending']} | {c['review']} | {seeds} |")
    lines.extend(['','每轮最多 40 次回复、7200 秒，执行 RoboTwin 原生步数限制和成功判定。有效失败保留。详见 [逐轮状态](status.json)。','',
                  '[论文 Table 9](https://arxiv.org/html/2610.23479v3) 的无 Skill 参考值为全 50 题每题 10 轮，411/500。此处仅统计当前清单。'])
    tmp=Path('report.partial')
    tmp.write_text('\n'.join(lines)+'\n')
    tmp.replace('report.md')


def main():
    if SHARED:
        from experiments.campaign import campaign
        campaign(Path.cwd(),'robotwin')
        if Path('pause').exists():
            raise SystemExit('Campaign paused')
    lock=Path('scheduler.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    jobs=json.loads(Path('manifest.json').read_bytes())
    if len({(j['task'],j['seed']) for j in jobs})!=len(jobs):
        raise ValueError('Duplicate seed within a task')
    state=Path('active.json')
    active=json.loads(state.read_bytes()) if state.exists() else {}
    while True:
        while True:
            try:
                if not os.waitpid(-1,os.WNOHANG)[0]:break
            except ChildProcessError:
                break
        active={k:v for k,v in active.items() if live(v['pid'])}
        free=sorted(set(range(10))-{v['slot'] for v in active.values()})
        rows=[]
        for i,job in enumerate(jobs):
            row=dict(job,state='pending')
            rows.append(row)
            key=str(i)
            if key in active:
                v=active[key]
                row.update(state='running',run=name(job,v['attempt']),**v)
                continue
            tries=[a for a in (1,2) if Path(name(job,a)+'.log').exists()]
            receipts=[(n,result) for n in tries if (result:=checked(job,n)) is not None]
            if receipts:
                (n,result),=receipts
                row.update(state='valid',run=name(job,n),success=result['success'],step=result['step'],
                           turns=result['turns'],reason=result['reason'])
                continue
            if tries:
                prev=Path(name(job,tries[-1]))
                log=prev/'turns.jsonl'
                if len(tries)>=2 or (log.exists() and log.stat().st_size):
                    row.update(state='review',run=prev.name)
                    continue
                if time.time()-Path(prev.name+'.log').stat().st_mtime<60:continue
            if not free or Path('pause').exists():continue
            if sum(r['state']=='review' for r in rows)>=3:continue
            gpu=free.pop(0)
            attempt=len(tries)+1
            run=name(job,attempt)
            with Path(run+'.log').open('x') as log:
                p=subprocess.Popen([sys.executable,'-Bu',str(TRIAL),key,str(gpu),str(attempt)],
                    stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
            active[key]=dict(slot=gpu,pid=p.pid,attempt=attempt)
            write(state,active)
            row.update(state='running',run=run,**active[key])
            print(time.ctime(),run,'slot',gpu,'pid',p.pid,flush=True)
        write(state,active)
        report(rows)
        if all(r['state']=='valid' for r in rows):return
        time.sleep(15)


if __name__=='__main__':
    main()
