"""Summarize only matched, completed RoboTwin seeds against a saved baseline."""
import json
from pathlib import Path


def pair_report(rows, baseline, reused):
    def key(r):
        return (r['task'], r['seed'])

    old = {key(r): r for r in baseline}
    keys = {key(r) for r in rows}
    if len(keys) != len(rows) or len(old) != len(baseline) or keys != set(old):
        raise ValueError('Expected exactly one baseline result per task and seed')
    if not reused <= keys or any(r['state'] != 'valid' for r in baseline):
        raise ValueError('Invalid reference or reused seed')
    for r in rows:
        if any(r[k] != old[key(r)][k] for k in ('limit', 'simulator_sha256')):
            raise ValueError('Mismatched simulator or step limit')
    tasks = list(dict.fromkeys(r['task'] for r in rows))
    finished = [r for r in rows if r['state'] == 'valid']
    total = sum(r['success'] for r in baseline)
    lines = [f'# RoboTwin · {len(tasks)} 题同初态对照', '',
             f'原版全组通过 {total}/{len(rows)}。新版已评 {len(finished)}/{len(rows)} 轮，含 {len(reused)} 轮复用记录。'
             '表内原版和新版只比较双方都有回执的相同初态。', '',
             '| 任务 | 原版 | 新版 | 失败转成功 | 成功转失败 | 待评 |',
             '|---|---:|---:|---:|---:|---:|']
    for task in tasks + [None]:
        group = [r for r in rows if task is None or r['task'] == task]
        pairs = [(old[key(r)]['success'],r['success']) for r in group if r['state']=='valid']
        n = len(pairs)
        left = f'{sum(a for a,b in pairs)}/{n}' if n else '—'
        right = f'{sum(b for a,b in pairs)}/{n}' if n else '—'
        lines.append(f"| {task or '总计'} | {left} | {right} | {pairs.count((False,True))} | "
                     f"{pairs.count((True,False))} | {len(group)-n} |")
    lines.extend(['', '该组按原版成绩筛选，只用于诊断，不更新原有全套成绩。'
                  ' [队列状态](report.md) · [逐轮记录](status.json)'])
    return '\n'.join(lines)+'\n'


def update(rows):
    previous = Path('previous.json')
    if not previous.exists():
        return
    reused = Path('reused.json')
    keys = {(r['task'],r['seed']) for r in json.loads(reused.read_bytes())} if reused.exists() else set()
    content = pair_report(rows, json.loads(previous.read_bytes()), keys)
    temp = Path('matched.partial')
    temp.write_text(content)
    temp.replace('matched.md')


if __name__ == '__main__':
    update(json.loads(Path('status.json').read_bytes()))
