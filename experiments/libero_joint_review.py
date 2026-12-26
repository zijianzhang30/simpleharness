"""Offline review of completed, straight-line LIBERO motions. No planner calls."""
import argparse
from collections import Counter
import json
from pathlib import Path
from types import SimpleNamespace

from simpleharness.adapters.libero.joint_review import straight_segment_risk


def read_rows(path):
    with path.open() as stream:
        yield from map(json.loads, stream)


def review(directory):
    """Use only the frame before each action for the prediction."""
    straight = set()
    for cell in read_rows(directory/'cells.jsonl'):
        args = cell.get('args') or ()
        if cell.get('op') != 'move' or not (cell.get('value') or {}).get('steps_used'):
            continue
        if ((len(args) == 6 and not args[5] and args[3] in ('xyz', 'delta', 'pose'))
                or (len(args) == 5 and args[3] in ('slide', 'retreat'))):
            straight.add(cell['step'])

    states, step = {}, 0
    for event in read_rows(directory/'events.jsonl'):
        if event['event'] == 'frame':
            states[event['id']] = SimpleNamespace(**event['state'])
        if event['event'] != 'transition':
            continue
        start = step
        step += event['steps']
        if (not event['steps'] or event['action'] != 'move' or start not in straight
                or len(event['target']) not in (3, 6)):
            continue
        state = states[event['before']]
        if state.joint_pos is None:
            continue
        risk = straight_segment_risk(state, event['target'])
        yield dict(episode=directory.name, start=start, steps=event['steps'],
                   joint=risk.joint_1based if risk else None,
                   side=risk.side if risk else None, status=event['status'])


def summarize(rows):
    flagged = [r for r in rows if r['joint'] is not None]
    return dict(actions=len(rows), statuses=Counter(r['status'] for r in rows),
                warnings=len(flagged), warning_statuses=Counter(r['status'] for r in flagged),
                affected_episodes=len({r['episode'] for r in flagged}),
                warned_joints=Counter(r['joint'] for r in flagged),
                stalled_steps=sum(r['steps'] for r in flagged if r['status'] == 'stalled'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('batches', type=Path, nargs='+')
    args = parser.parse_args()
    for folder in args.batches:
        rows = []
        for receipt in sorted(folder.glob('*/result.json')):
            info = json.loads(receipt.read_bytes())
            if (info.get('benchmark') == 'libero-pro' and info.get('status') == 'completed'
                    and info.get('skill') is False and info.get('model') != 'scripted-check'):
                rows.extend(review(receipt.parent))
        print(folder, json.dumps(summarize(rows)))


if __name__ == '__main__':
    main()
