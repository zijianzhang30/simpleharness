"""Read-only audit. No simulator, model, queue or GPU imports."""
from collections import Counter
import csv
import json
from pathlib import Path

RUNS = Path(__file__).resolve().parents[1]/'runs'


def require(ok,context):
    if not ok:
        raise ValueError(f'Inconsistent receipt {context}')


def read(directory, name):
    return json.loads((directory/name).read_bytes())


def historical():
    twin = []
    for name,size,feedback in [('robotwin30-20261220',500,False),
                               ('robotwin-feedback160-20261220',160,True)]:
        folder = RUNS/name
        group = {}
        for row in read(folder,'status.json'):
            key = row['task'],row['seed']
            raw = read(folder/row['run'],'result.json')
            require(row['state']=='valid' and key not in group and
                    all(raw[k]==row[k] for k in ('task','seed','success','simulator_sha256')) and
                    raw['step_limit']==row['limit'] and raw['replies']==40 and raw['budget_s']==7200 and
                    raw.get('feedback',False) is feedback and not raw['skill'] and not raw['depth'] and
                    raw['success']==(raw['reason']=='native_success'),row['run'])
            group[key] = row
        require(len(group)==size,name)
        twin.append(group)
    old,new = twin
    require(set(new)<=set(old) and all(old[k][f]==new[k][f] for k in new
            for f in ('limit','simulator_sha256')),'paired conditions')
    pairs = Counter((old[k]['success'],new[k]['success']) for k in new)
    total = sum(r['success'] for r in old.values())
    gain,loss = pairs[False,True],pairs[True,False]

    base = RUNS/'bimanual5-20261220'
    with (base/'slots.csv').open(encoding='utf-8-sig') as f:
        slots = [r for r in csv.DictReader(f) if r['method']=='SimpleHarness']
    require(len(set((base/r['source']).resolve() for r in slots))==len(slots)==25,'R5 duplicates')
    budgets = Counter()
    for r in slots:
        raw = read(base,r['source'])
        require(r['state'] in ('history','valid') and raw['task_id']==r['task'] and raw['evaluation_validity']=='valid'
                and raw['success']==bool(int(r['native_success'])),r['run'])
        budgets['/'.join(r[k] for k in ('decision_limit','turn_limit','policy_seconds'))]+=1

    dojo = RUNS/'robodojo-x5-340-20261221'
    rows = read(dojo,'status.json')
    valid = [r for r in rows if r['state']=='valid']
    require(len({(r['task'],r['seed'],r['layout']) for r in valid})==len(valid),'Dojo duplicates')
    for r in valid:
        raw = read(dojo/r['run'],'result.json')
        require(raw['backend']=='simpleharness-x5' and not raw['skill'] and not raw['depth'] and
                all(raw[k]==r[k] for k in ('task','seed','layout','layout_sha256','success')) and
                raw['step']==raw['verdict']['step'] and raw['success']==raw['verdict']['success'],r['run'])
    return dict(robotwin=dict(baseline=[total,len(old)],feedback_subset=[sum(r['success'] for r in new.values()),len(new)],
                              gain=gain,loss=loss,diagnostic_mixed_only=[total+gain-loss,len(old)]),
                llm4robot=dict(success=sum(int(r['native_success']) for r in slots),n=len(slots),
                               seeds=Counter(r['seed'] for r in slots),decisions_turns_seconds=budgets),
                robodojo=dict(x5=[sum(r['success'] for r in valid),len(valid)],states=Counter(r['state'] for r in rows)))


def check_shared(receipts):
    """Validate policy provenance independently of each benchmark's native scoring."""
    expected = {'robotwin':'hexashell-v2','robodojo':'hexashell-v2',
                'llm4robot':'r5-native','libero-pro':'panda-native'}
    profiles, limits = {}, {}
    core = None
    for row in receipts:
        name = row.get('benchmark')
        require(name in expected and row.get('backend')=='simpleharness-aligned' and
                row.get('motion')==expected[name] and row.get('harness_version')=='shared-v1'
                and row.get('skill') is False,name)
        hashes = ['core_sha256','adapter_sha256','guide_sha256','worker_sha256']
        if (row.get('capabilities') or {}).get('compartments'):
            hashes.append('layout_sha256')
        for key in hashes:
            digest = row.get(key,'')
            require(isinstance(digest,str) and len(digest)==64 and all(c in '0123456789abcdef' for c in digest),key)
        core = core or row['core_sha256']
        require(row['core_sha256']==core,'mixed shared core versions')
        profile = tuple(row.get(k) for k in ('adapter_sha256','guide_sha256','worker_sha256','motion','replies',
                        'budget_s','depth','camera_source','max_decisions'))
        require(None not in profile[:-1] and (name!='llm4robot' or profile[-1] in (60,120)),name)
        profile += (row.get('layout_sha256'),row.get('precision_sha256'))
        if (row.get('capabilities') or {}).get('precision_motion'):
            require(bool(row.get('precision_sha256')), 'missing precision motion version')
        require(profiles.setdefault(name,profile)==profile,f'mixed {name} configuration')
        if name != 'llm4robot':
            limit = row.get('step_limit')
            require(type(limit) is int and limit>0,f'missing or invalid {name} step_limit')
            # RoboTwin and Dojo use per-task horizons. LIBERO uses a campaign budget.
            scope = (name,None if name=='libero-pro' else row.get('task'))
            require(limits.setdefault(scope,limit)==limit,f'mixed {name} control step budgets')
            require(type(row.get('step')) is int and 0<=row['step']<=limit,'invalid step count')
            if 'horizon' in row:
                require(row['horizon']==limit,'horizon mismatch')
            if 'verdict' in row:
                verdict = row['verdict']
                require(isinstance(verdict,dict) and type(verdict.get('step')) is int
                        and verdict['step']==row['step'] and verdict.get('step_limit')==limit,
                        'native step budget mismatch')
    require(core,'missing policy receipts')
    return sorted(profiles)


if __name__=='__main__':
    print(json.dumps(historical(),indent=2,ensure_ascii=False))
