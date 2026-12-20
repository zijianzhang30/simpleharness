"""Export per-decision summaries for offline inspection after a valid run."""
from pathlib import Path
import json
import math
import re

root = Path(__file__).resolve().parents[2]


def trace(folder):
    result = json.loads((folder/'result.json').read_bytes())
    assert result['evaluation_validity']=='valid'
    rows = []
    for line in (folder/'cells.jsonl').open():
        event = json.loads(line)
        if 'transition' not in event:
            continue
        t = event['transition']
        reason = re.search(r'\[([a-z_]+)\]', t['message'])
        failure = ('trajectory_overlap' if 'trajectories overlap' in t['message']
                   else reason[1] if reason else t['status'])
        rows.append(dict(n=len(rows)+1, cell=event['cell'], op=t['op'],
                         arm=t['args'][0] if t['op']!='sync' else 'both',
                         state=t['status'], steps=t['steps_used'], reason=failure, samples=0))
    assert len(rows)==result['decisions']
    n = 0
    nut = folder.name.startswith('L3-02')
    for line in (folder/'episode.jsonl').open():
        e=json.loads(line)
        if e['event']=='decision':
            n+=1
            assert n==e['step']
        if e['event']!='physics' or not e.get('evaluation') or not n:
            continue
        c=e['evaluation']['metrics'].get('criteria')
        if not c:
            continue
        row=rows[n-1]
        row['samples']+=1
        if nut:
            dual=c['body_held'] and c['nut_held'] and c['body_picked_up']
            row.update(picked=c['body_picked_up'], body=c['body_held'], nut=c['nut_held'],
                       dual_ticks=row.get('dual_ticks',0)+int(dual), angle=math.degrees(c['relative_turn_rad']),
                       rise=1000*c['relative_rise_m'])
        else:
            row.update(angle=c['common_rotation_progress_deg'], both=c['simultaneous_push_witness'],
                       push=1000*c['simultaneous_push_distance_m'], books=c['books_in_target'],
                       stacked=c['upper_book_supported_by_lower'])
        row['peak']=max(row.get('peak',row['angle']),row['angle'])
    assert n==len(rows)
    return rows


if __name__=='__main__':
    data={}
    for task in ['L3-02','L3-03']:
        for tag in ['sol02','contact01']:
            name=task+'_'+tag
            data[name]=trace(root/'runs/eval'/name)
    print(json.dumps(data,indent=2))
