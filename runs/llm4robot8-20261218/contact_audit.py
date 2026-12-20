"""Compute post-episode diagnostics from native evaluator records. No policy import."""
import json
import math
from pathlib import Path
from collections import Counter

root = Path(__file__).resolve().parents[2]
ref = root.parent/'llm4robot-continual-20261206'


def read(path):
    return json.loads(path.read_bytes())


def stages(folder):
    task = folder.name[:5]
    r = read(folder/'result.json')
    assert r['evaluation_validity']=='valid'
    measures=[]
    decisions=0
    counts=Counter()
    for line in (folder/'episode.jsonl').open():
        e=json.loads(line)
        if e['event']=='decision':
            decisions+=1
        if e['event']=='physics' and e.get('evaluation') and decisions:
            metrics=e['evaluation']['metrics']
            if metrics.get('criteria'):
                measures.append((decisions, metrics['criteria']))
    assert decisions==r['decisions'] and measures
    def first(test):
        return next((d for d,c in measures if test(c)),None)
    def peak(key):
        return max(c[key] for _,c in measures)
    item=dict(directory=folder.name,decisions=decisions,success=r['success'],end=r['termination_reason'])
    if task=='L3-02':
        dual=lambda c: c['body_held'] and c['nut_held'] and c['body_picked_up']
        item.update(pick=first(lambda c:c['body_picked_up']),dual_grasp=first(dual),
                    dual_ticks=sum(dual(c) for _,c in measures),
                    peak_turn_deg=math.degrees(peak('relative_turn_rad')),peak_rise_mm=1000*peak('relative_rise_m'),
                    witness=first(lambda c:c['rotation_witness']),removal=first(lambda c:c['bimanual_removal_observed']))
    if task=='L3-01':
        item.update(held=first(lambda c:c['cap_held']),removed=first(lambda c:c['cap_removal_observed']),
                    max_gap_held_mm=max((1000*c['neck_clearance_m'] for _,c in measures if c['cap_held']),default=None),
                    final_gap_mm=1000*measures[-1][1]['neck_clearance_m'])
    if task=='L3-03':
        d,c=max(measures,key=lambda dc:dc[1]['common_rotation_progress_deg'])
        item.update(peak_step=d,peak_deg=c['common_rotation_progress_deg'],
                    end_deg=measures[-1][1]['common_rotation_progress_deg'],
                    first_pair=first(lambda c:c['simultaneous_push_witness']),
                    simultaneous_mm=1000*peak('simultaneous_push_distance_m'),
                    max_in_target=peak('books_in_target'),final_in_target=measures[-1][1]['books_in_target'],
                    lost_support=first(lambda c:not c['upper_book_supported_by_lower']))
    if (folder/'cells.jsonl').is_file():
        for line in (folder/'cells.jsonl').open():
            e=json.loads(line)
            if 'transition' in e:
                t=e['transition']
                counts[t['op']+'_'+t['status']]+=1
                if 'start_collision' in t['message']:
                    counts['start_collision']+=1
        item['actions']=counts
    return item


def main():
    data=[]
    for i in range(1,6):
        for row in read(ref/'rounds'/f'{i:02}.json'):
            if row['task'] in ['L3-01','L3-02','L3-03']:
                data.append(stages(Path(row['native_artifact'])))
    for path in sorted((root/'runs/eval').glob('L3-0[123]_*/result.json')):
        if read(path)['evaluation_validity']=='valid':
            data.append(stages(path.parent))
    print(json.dumps(data,indent=2))


if __name__=='__main__':
    main()
