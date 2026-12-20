"""Offline wall-clock decomposition. Run r5 on the original host, libero on client."""
from collections import Counter
import json
from pathlib import Path
from statistics import median, mean
import sys

here = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_bytes())


def host(folder):
    r = read(folder/'result.json')
    g = read(folder/'generation.json')
    events = [json.loads(line) for line in (folder/'cells.jsonl').read_text().splitlines()]
    cards = [x['observation'] for x in events if 'observation' in x]
    files = sorted((folder/'workspace').glob('cell_*.py'))
    counts = Counter(x['cell'] for x in events if 'transition' in x)
    assert len(files)==g['cells'] and len(cards) in (len(files),len(files)+1)
    assert sum(counts.values()) == r['decisions']
    metrics = list(map(json.loads, (folder/'metrics_events.jsonl').read_text().splitlines()))
    assessments = [e['utc_unix_s'] for e in metrics if e['event']=='native_assessment']
    assert len(assessments)==r['decisions']+2+int(r['success'])
    # Files were written synchronously before executing each Cell. The host records
    # generation just after the worker exits. Bound the timing error using adjacent
    # observations and the first native frame. Fail if mtimes have been replaced.
    wall, policy = r['wall_time_s'], g['policy_s']
    end = (folder/'generation.json').stat().st_mtime
    start = end-policy
    cells = [f.stat().st_mtime for f in files]
    obs = [start+900-o['seconds_left'] for o in cards]
    assert 0 < start-assessments[0] < 5
    assert all(a <= t <= b+.25 for a,t,b in zip(obs,cells,obs[1:]+[end]))
    waits = [t-a for a,t in zip(obs,cells)]
    if len(cards)>len(cells):
        waits.append(end-obs[-1])
    motion_spans = []
    actions = []
    dt = read(folder/'effective_config.json')['runtime']
    substeps = round(dt['control_dt_s']/dt['physics_dt_s'])
    events = [e['transition'] for e in events if 'transition' in e]
    decision = 0
    for n,t in enumerate(cells,1):
        if counts[n]:
            for _ in range(counts[n]):
                row = events[decision]
                decision += 1
                duration = assessments[decision]-t if _==0 else assessments[decision]-assessments[decision-1]
                actions.append(dict(n=decision,cell=n,op=row['op'],status=row['status'],
                                    steps=row['steps_used'],seconds=round(duration,4)))
            elapsed = assessments[decision]-t
            assert elapsed>=-.1 and (n==len(obs) or assessments[decision] <= obs[n]+.25)
            motion_spans.append(dict(cell=n,decisions=counts[n],seconds=round(elapsed,3)))
    return dict(run=folder.name, success=r['success'], wall_s=wall, policy_s=policy,
                cells=len(cells), steps=r['completed_steps'], tool_s=policy-sum(waits),
                other_s=sum(waits), motion_s=sum(v['seconds'] for v in motion_spans),
                spans=motion_spans, intervals=waits, substeps=substeps, actions=actions, first_frame_to_policy_s=start-assessments[0])


def client(folder):
    r = read(folder/'result.json')
    turns = read(folder/'tool_turns.json')
    assert (r['model'],r['reasoning_effort'],r['status'])==('gpt-6.2-sol','high','completed')
    assert len(turns)==r['tool_turns']
    seconds = sum(t['elapsed_s'] for t in turns)
    return dict(run=folder.name,success=r['environment_success'],wall_s=r['total_wall_s'],
                policy_s=r['policy_wall_s'],cells=len(turns),steps=r['env_steps'],tool_s=seconds,
                other_s=r['policy_wall_s']-seconds,
                motion_s=sum(t['elapsed_s'] for t in turns if t['moved']))


def summarize(rows):
    for r in rows:
        r['startup_and_finish_s']=r['wall_s']-r['policy_s']
        r['per_cell_s']=r['policy_s']/r['cells']
    data = dict(rows=rows)
    for metric in [median,mean]:
        data[metric.__name__]={k:round(metric(r[k] for r in rows),3) for k in rows[0] if k.endswith('_s') or k=='cells'}
    return data


if __name__=='__main__':
    if sys.argv[1]=='r5':
        data = {row['folder'] for row in read(here/'audit.json')['current'].values()}
        print(json.dumps(summarize([host(here.parent/'eval'/d) for d in sorted(data)]),indent=2))
    else:
        folders = ('native380-20261217','native-paired38-20261217')
        print(json.dumps({d:summarize([client(p.parent) for p in sorted((here.parent/d).glob('*/result.json'))])
                          for d in folders},indent=2))
