"""Read only the benchmark's diagnostics after execution. Never import this in a policy."""
from pathlib import Path
import ast
import json
import numpy as np

root = Path(__file__).resolve().parents[2]
reference = root.parent/'llm4robot-continual-20261206'


def read(path):
    return json.loads(path.read_bytes())


def score(d):
    r, g = read(d/'result.json'), read(d/'generation.json')
    assert r['evaluation_validity'] == 'valid' and r['task_evaluated'] and r['status'] == 'finished'
    assert not r['error'] and type(r['success']) is bool
    assert (r['assessment']['status'] == 'succeeded') == r['success']
    assert g['model_requested'] == 'gpt-6.2-sol' and g['reasoning_effort'] == 'high'
    assert r['executed_actions'] + r['rejected_actions'] == r['decisions'] <= 60
    return dict(folder=d.name, success=r['success'], decisions=r['decisions'], executed=r['executed_actions'],
                rejected=r['rejected_actions'], timeout=r['action_timeouts'], end=r['termination_reason'],
                criteria=r['assessment']['metrics']['criteria'])


def compare(d, old):
    assert read(d/'effective_config.json') == read(old/'effective_config.json'), d
    assert (d/'instruction.txt').read_bytes() == (old/'instruction.txt').read_bytes()
    layout = 'initial_layout.json'
    if (old/layout).exists():
        assert read(d/layout) == read(old/layout)
    diffs = {}
    for name in ['overview','left_wrist','right_wrist']:
        rel = Path('depth')/name/'000000.npy'
        a, b = [np.load(p/rel, allow_pickle=False) for p in (d, old)]
        valid = np.isfinite(a) & (a>0)
        used = valid & np.isfinite(b) & (b>0)
        assert used.any()
        delta = np.abs(a[used]-b[used])
        diffs[name] = dict(overlap_pixels=int(used.sum()), median_mm=round(float(np.median(delta))*1000,4),
                           fraction_over_5mm=round(float(np.mean(delta>.005)),6))
    return diffs


def main():
    data = dict(historical={}, current={}, contact={}, excluded=[])
    prior = {}
    for i in range(1,6):
        rows = read(reference/'rounds'/f'{i:02}.json')
        assert len(rows)==len({r['task'] for r in rows})==8
        for r in rows:
            task = r['task']
            d = Path(r['native_artifact'])
            item = score(d)
            assert r['eligible'] and r['native_success']==item['success'] and r['seed']==72999+i
            if i==1:
                assert not r['note_sha256'] and not r['operator_sha256']
                prior[task] = d
            data['historical'].setdefault(task, []).append(dict(seed=r['seed'], **item))
    evaluated = root/'runs/eval'
    for path in sorted([*evaluated.glob('L*-*_sol0[123]/result.json'),
                        *evaluated.glob('L3-0[23]_contact01/result.json')]):
        d=path.parent
        task=d.name.split('_')[0]
        r=read(path)
        if r['status']=='error' and not r['task_evaluated']:
            data['excluded'].append(dict(folder=d.name,error=r['error'],decisions=r['decisions']))
            continue
        item=score(d)
        g=read(d/'generation.json')
        assert g['runtime']=='simpleharness' and g['status']=='finished' and not g.get('sam3_checkpoint')
        assert g['cells']==len(list((d/'workspace').glob('cell_*.py'))) <= 40
        contact=d.name.endswith('_contact01')
        group = data['contact' if contact else 'current']
        assert task not in group and bool(g.get('contact'))==contact
        runtime = read(d/'effective_config.json')['runtime']
        invalid = []
        for f in sorted((d/'workspace').glob('cell_*.py')):
            try:
                ast.parse(f.read_text())
            except SyntaxError:
                invalid.append(int(f.stem.split('_')[1]))
        cards=[json.loads(line)['observation'] for line in (d/'cells.jsonl').read_text().splitlines()
               if 'observation' in json.loads(line)]
        assert cards[0]['task']==task and cards[0]['state']['decisions']==0
        assert len(cards)<=40 and cards[0]['seconds_left']<=900
        group[task]=dict(**item, invalid_syntax=invalid,
                                  physics_substeps=round(runtime['control_dt_s']/runtime['physics_dt_s']), seed=73000, cells=g['cells'], policy_s=round(g['policy_s'],2),
                                  depth=compare(d,prior[task]), observations=len(cards),
                                  errors_seen=sum('Traceback (most recent call last)' in x['output'] for x in cards))
    assert set(data['current'])==set(prior)
    assert set(data['contact'])=={'L3-02','L3-03'}
    print(json.dumps(data,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
