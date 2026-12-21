"""Compare logged commands for matching validated RoboDojo trials. No actuation."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np


def index(folder, episodes):
    data = {}
    for row in json.loads((folder/'status.json').read_text()):
        if row['state'] != 'valid':
            continue
        run = row['run']
        path = episodes/folder.name/'episodes'/run
        if not (path/'result.json').exists():
            continue  # A snapshot may end before the live queue.
        receipt = json.loads((path/'result.json').read_text())
        if receipt != json.loads((folder/run/'result.json').read_text()):
            raise ValueError(f'Mismatched receipt for {run}')
        key = tuple(receipt[k] for k in ('task', 'seed', 'layout', 'layout_sha256'))
        if key in data or row['success'] != receipt['success']:
            raise ValueError(f'Inconsistent or duplicate trial {key}')
        data[key] = path, receipt
    return data


def commands(path, receipt, threshold):
    actions = [json.loads(line) for line in (path/'actions.jsonl').read_text().splitlines()]
    observations = [json.loads(line)['state'] for line in (path/'observations.jsonl').read_text().splitlines()]
    steps = receipt['verdict']['step']
    new = receipt.get('backend') == 'simpleharness-x5'
    missing = int(not new and receipt['reason'] == 'native_end')
    if len(actions)+missing != steps or observations[0]['step'] != 0:
        raise ValueError(f'Unexpected log length {path}')
    if any((r['step'] if new else r['seq']-2) != i for i,r in enumerate(actions)):
        raise ValueError(f'Nonconsecutive steps {path}')
    arms = ('left','right')

    def measured(s):
        return np.array([s[a]['q'] if new else s['arms'][a]['joints'] for a in arms])

    q = np.array([measured(observations[0])] +
                 [[r['action'][a+'_arm_joint_state'] for a in arms] for r in actions])
    start = observations[0] if new else observations[0]['arms']
    g = np.array([[start[a]['command'] for a in arms]] +
                 [[r['action'][a+'_ee_joint_state'][0] for a in arms] for r in actions])
    dq = np.max(np.abs(np.diff(q, axis=0)), axis=(1,2))
    dg = np.max(np.abs(np.diff(g, axis=0)), axis=1)
    # Mutually exclusive command classes. Holds include waits and settling.
    motion = dq > threshold
    grip = (dg > .001) & ~motion
    seen = {s['step']: s for s in observations if 0 < s['step'] < len(q)}
    lag = [np.max(np.abs(q[i]-measured(s))) for i,s in seen.items()]
    return Counter(steps=steps, moving=int(motion.sum()), grip_only=int(grip.sum()),
                   hold=int((~motion & ~grip).sum()), unlogged=missing, turns=receipt['turns'],
                   wrist_early=int(np.max(abs(q[1:31,:,4]))>3.0),
                   wrist_total=int(np.sum(np.max(abs(q[1:,:,4]),axis=1)>1.6)),
                   observed=len(lag), lag_above_0_2=sum(int(x>.2) for x in lag),
                   command_travel=float(dq.sum()))


def compare(old, new, episodes, threshold=.005):
    before, after = (index(d, episodes) for d in (old, new))
    pairs = []
    for k in sorted(before.keys() & after.keys()):
        row = dict(task=k[0], seed=k[1], layout=k[2], layout_hash=k[3])
        for label, data in [('old',before), ('new',after)]:
            path, r = data[k]
            row[label] = dict(run=path.name, success=r['success'], reason=r['reason'],
                              **commands(path, r, threshold))
        pairs.append(row)
    return pairs


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('old', type=Path)
    cli.add_argument('new', type=Path)
    cli.add_argument('episodes', type=Path, help='Snapshot with <campaign>/episodes/<run> subfolders')
    cli.add_argument('--threshold', type=float, default=.005)
    args = cli.parse_args()
    print(json.dumps(compare(**vars(args)), indent=2))
