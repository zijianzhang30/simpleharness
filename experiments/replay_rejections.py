"""Replay rejected RoboDojo act requests from recorded states, without issuing actions."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

from simpleharness.manipulation.aligned_motion import HexaMotion
from simpleharness.manipulation import RouteError


def replay(folder):
    motion = HexaMotion('robodojo', .765)
    with (folder/'observations.jsonl').open() as stream:
        states = {s['step']:s for row in stream for s in [json.loads(row)['state']]}
    counts = Counter()
    with (folder/'calls.jsonl').open() as stream:
        for row in map(json.loads,stream):
            result = row.get('value')
            if isinstance(result,dict) and 'state' in result:
                state = result['state']
                states[state['step']] = state
            if row['op'] != 'act' or not row.get('error','').startswith('no feasible route'):
                continue
            poses,grips,linear,preview,wait = row['args']
            if preview:
                continue
            state = states[row['step']]
            budget = state['remaining']
            try:
                motion.plan(state,poses or {},grips or {},budget,linear=linear)
            except RouteError as exc:
                alt = None
                if not grips and not wait:
                    alt = motion.suggest(state,poses,budget,exc,linear=linear)
                counts[alt['kind'] if alt else 'unresolved'] += 1
            else:
                counts['exact'] += 1
    return counts


if __name__ == '__main__':
    folders = sorted(p.parent for p in Path(sys.argv[1]).glob('*/result.json'))
    with ProcessPoolExecutor(max_workers=4) as pool:
        results = dict(zip((d.name for d in folders),pool.map(replay,folders)))
    print(json.dumps(dict(episodes=results,total=sum(results.values(),Counter())),indent=2))
