"""Match the first audited validation trials by task, seed and settled-state digest."""
import csv
import hashlib
import json
from pathlib import Path


def read(path):
    return path.read_bytes()


def digest(path):
    return hashlib.sha256(read(path)).hexdigest()


def load(path):
    return json.loads(read(path))


def pairs(previous, screen):
    """Use valid historical Astra outcomes only. No ranking or best-of selection."""
    previous, screen = Path(previous), Path(screen)
    with (previous/'scores.csv').open(encoding='utf-8-sig') as f:
        original = {}
        for row in csv.DictReader(f):
            if row['status'] != 'completed' or row['seed'] != '10':
                continue
            key = row['key']
            if key in original:
                raise ValueError(f'Duplicate old score {key}')
            original[key] = row
    seen = set()
    for entry in load(screen/'status.json'):
        key = entry['task']
        if key in seen or not key.endswith('_s10') or entry['seed'] != 10:
            raise ValueError(f'Invalid screen key {key}')
        seen.add(key)
        if type(entry['success']) is not bool or key not in original:
            continue
        row = original[key]
        a, b = previous/row['folder'], screen/key
        before, after = load(a/'result.json'), load(b/'result.json')
        for p in (a,b):
            cfg = load(p/'comparison.json')
            if (cfg['model'] != 'gpt-6-astra' or cfg['effort'] != 'high' or
                    cfg['seed'] != 10 or cfg['skill'] is not False or cfg['live'] is not True
                    or cfg['control_steps'] != 520 or cfg['python_calls'] != 40 or
                    digest(p/'settled-state.json') != row['settled_sha256']):
                raise ValueError(f'Unmatched run {key}')
        if (before['suite'] != after['suite'] or before['task'] != after['task']
                or before['seed'] != after['seed'] or before['seed'] != 10
                or before['status'] != 'completed' or after['status'] != 'completed'
                or after['success'] is not entry['success'] or row['success'] not in ('True','False')):
            raise ValueError(f'Inconsistent receipt {key}')
        yield dict(key=key,old=row['success']=='True',current=entry['success'],
                   settled_sha256=row['settled_sha256'],old_steps=before.get('step',int(row['steps'])),
                   current_steps=after['step'])


def regressions(previous, screen):
    return {p['key']:p for p in pairs(previous,screen) if p['old'] and not p['current']}


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('previous',type=Path)
    parser.add_argument('screen',type=Path)
    args=parser.parse_args()
    print(json.dumps(regressions(args.previous,args.screen),indent=2))
