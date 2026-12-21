"""Build this pilot or extend it in-place using the matched RoboTwin learning split."""
import argparse
import hashlib
import json
from pathlib import Path

from trial import SIX

PINS = {
    'seeds.json': 'c2dadd8e68194423a3e293e89a26620ffe3e44f348ac0caaf4c7b0b140a38313',
    'protocol.py': 'fb21c3873588201a8ebc6493272f57a30ac81182f5011cfbf2f69c727019cc66',
    'sim.py': '32ac373d17b17186207c327ea123a19c5bbcee310dea35f3808288c3230678b9'
}


def make_jobs(protocol, step_limits, size):
    import yaml
    import ast
    for name, digest in PINS.items():
        if hashlib.sha256((protocol / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f'Unexpected protocol version for {name}')
    seeds = json.loads((protocol / 'seeds.json').read_bytes())['tasks']
    limits = yaml.safe_load(step_limits.read_bytes())
    assignments = {node.targets[0].id: ast.literal_eval(node.value)
                   for node in ast.parse((protocol/'protocol.py').read_text()).body
                   if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
                   and node.targets[0].id in ('STEP_LIMITS', 'EPISODE_S', 'REPLIES')}
    if len(seeds) != 50 or set(seeds) != set(limits) or assignments != dict(
            STEP_LIMITS=limits, EPISODE_S=7200, REPLIES=40):
        raise ValueError('Unexpected evaluation settings')
    jobs = []
    for tasks, rounds in [(SIX,range(5)), (sorted(set(seeds)-set(SIX)),range(5)), (sorted(seeds),range(5,10))]:
        for i in rounds:
            for task in tasks:
                seed = seeds[task]['learn'][i]
                if type(seed) is not int or not 0 <= seed < 100000:
                    raise ValueError((task, seed))
                jobs.append(dict(task=task, seed=seed, limit=limits[task], simulator_sha256=PINS['sim.py']))
    if len({(v['task'],v['seed']) for v in jobs}) != 500:
        raise ValueError('Incomplete or duplicate learning set')
    return jobs[:size]


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('adapter', type=Path, help='hexashell/benches/robotwin directory')
    ap.add_argument('limits', type=Path, help='RoboTwin _eval_step_limit.yml')
    ap.add_argument('output', type=Path)
    ap.add_argument('--size', choices=(30,250,500), type=int, default=30)
    args = ap.parse_args()
    jobs = make_jobs(args.adapter,args.limits,args.size)
    with args.output.open('x') as f:
        json.dump(jobs,f,indent=2)
