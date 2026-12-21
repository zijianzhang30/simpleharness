"""Compare three L3-02 endpoints on the same audited bimanual trials, offline."""
import argparse
import csv
import json
import math
from pathlib import Path

METHODS = ('SimpleHarness', 'PyRUA-Lean', 'HexaShell', 'ASPIRE')
TASKS = ('L1-04', 'L2-01', 'L2-02', 'L3-02', 'L3-03')


def endpoints(result):
    if (result['task_id'] != 'L3-02' or result['status'] != 'finished'
            or result['evaluation_validity'] != 'valid'
            or result['task_evaluated'] is not True or result['executed_actions'] < 1):
        raise ValueError('Expected a valid, completed L3-02 trial with actions')
    c = result['assessment']['metrics']['criteria']
    native, detached, turned = result['success'], c['nut_detached'], c['rotation_witness']
    if any(type(v) is not bool for v in (native, detached, turned)):
        raise ValueError('Missing boolean outcome')
    return native, detached and turned, detached


def comparison_table(rows, nut_scores):
    """Only change the nut endpoint. Keep native results on the four other tasks."""
    lines = ['# 双臂五题 · 螺母按旋拧并分离计分', '',
             '本表采用组内事后计分，其他四题沿用原生判定。总分只计已完成的有效回合。每种方法计划 25 次。',
             '螺母采用 1.5 mm 啮合和 studmax。ASPIRE 的螺母回合使用固定 CaP 经验，其他任务按实际提示词单列。', '',
             '| 方法 | 套杯 | 拔笔帽 | 抽书 | 旋拧并分离 | 旋转推书 | 总分 | 成功率 |',
             '|---|---|---|---|---|---|---|---|']
    if len(rows) != len(METHODS) * len(TASKS) * 5:
        raise ValueError('Expected the full task matrix with pending slots included')
    valid = [r['run'] for r in rows if r['state'] == 'valid']
    if len(set(valid)) != len(valid) or '' in valid:
        raise ValueError('Missing or duplicate run')
    for method in METHODS:
        cells = [method]
        passed = completed = 0
        for task in TASKS:
            trials = [r for r in rows if r['method'] == method and r['task'] == task]
            if len(trials) != 5:
                raise ValueError(f'Expected five slots for {method} {task}')
            outcomes = []
            for r in trials:
                if r['state'] != 'valid':
                    continue
                if r['success'] not in ('True', 'False'):
                    raise ValueError(f"Invalid native outcome for {r['run']}")
                outcomes.append(nut_scores[r['run']] if task == 'L3-02' else r['success'] == 'True')
            passed += sum(outcomes)
            completed += len(outcomes)
            cells.append(f'{sum(outcomes)}/{len(outcomes)}' if outcomes else '待评')
        cells.extend([f'{passed}/{completed}', f'{passed / completed:.1%}' if completed else '待评'])
        lines.append('| ' + ' | '.join(cells) + ' |')
    lines.extend(['', '复用回合的模型版本、预算与初态有差异。逐次原始记录见 [slots.csv](slots.csv)。', ''])
    return lines


def render(slots, comparison=False):
    runs = slots.resolve().parents[1]
    with slots.open(encoding='utf-8-sig') as stream:
        rows = list(csv.DictReader(stream))
    nut_scores = {}
    lines = ['## L3-02 计分对照 · 1.5 mm 啮合，studmax' if comparison else '# L3-02 计分对照 · 1.5 mm 啮合，studmax', '',
             '仅使用已核验的回合。每种方法目标 5 次。各列使用同一批回执，统计回合结束时的状态。',
             '组内主指标为旋拧并分离，要求回合结束时同时有有效旋转及上升证据和分离记录。允许分离时松开夹爪。只看分离和原生通过两列保留作对照。', '',
             '| 方法 | 原生通过 | 旋拧并分离 | 只看分离 |', '|---|---|---|---|']
    detail = ['', '| 方法 | 种子 | 有效净转角 | 有旋转及上升证据 | 已分离 | 原生通过 | 回合 |',
              '|---|---|---|---|---|---|---|']
    for method in METHODS:
        trials = sorted((r for r in rows if r['method'] == method and r['task'] == 'L3-02'),
                        key=lambda r: int(r['seed']))
        if [int(r['seed']) for r in trials] != list(range(73000, 73005)):
            raise ValueError(f'Unexpected seeds for {method}')
        values = []
        for r in trials:
            if r['state'] != 'valid':
                continue
            root = 'llm4robot8-20261218' if method == 'SimpleHarness' else 'nut15-20261220'
            folder = runs / root / r['run']
            audit = json.loads((folder / 'checked.json').read_bytes())
            result = json.loads((folder / 'result.json').read_bytes())
            native, removed, detached = endpoints(result)
            if (r['origin'] != '1.5mm studmax' or r['decision_limit'] != '120'
                    or audit['method'] != method or audit['seed'] != int(r['seed'])
                    or audit['run'] != r['run'] or audit['native_success'] != native
                    or audit['detached'] != detached or str(native) != r['success']):
                raise ValueError(f'Inconsistent receipt for {folder}')
            if method == 'ASPIRE':
                prompt = json.loads((folder / 'protocol.json').read_bytes())['prompt']
                if r['task_skill'] != 'CaP notes' or 'CaP development observations' not in prompt:
                    raise ValueError(f'Missing CaP notes for {folder}')
            elif r['task_skill'] != 'off':
                raise ValueError(f'Unexpected skill for {folder}')
            nut_scores[r['run']] = removed
            values.append((native, removed, detached))
            c = result['assessment']['metrics']['criteria']
            angle = math.degrees(c['relative_turn_rad'])
            flags = ['是' if v else '否' for v in (c['rotation_witness'], detached, native)]
            detail.append('| ' + ' | '.join([method, r['seed'], f'{angle:.1f}°', *flags, r['run']]) + ' |')
        counts = [f'{sum(col)}/{len(values)}' for col in zip(*values)] if values else ['待评'] * 3
        lines.append('| ' + ' | '.join([method, *counts]) + ' |')
    prefix = comparison_table(rows, nut_scores) if comparison else []
    return '\n'.join(prefix + lines + detail) + '\n'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('slots', type=Path)
    parser.add_argument('--comparison', action='store_true', help='Include all five tasks')
    args = parser.parse_args()
    print(render(args.slots, comparison=args.comparison), end='')
