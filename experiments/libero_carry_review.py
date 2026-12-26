"""Replay single-segment transfers from archived measurements without model or simulator calls."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from experiments.libero_regression import load
from simpleharness.manipulation import so3
from simpleharness.manipulation.carry_review import review_transfer
from simpleharness.manipulation.payload import estimate_payload
from simpleharness.manipulation.planning import PlanRejected
from simpleharness.perception.geometry import Camera
from simpleharness.perception.wrist_calibration import WristMount


def _views(path, hand, fixed, mount):
    wrist = mount.at(hand.eef_pos, hand.eef_quat)
    views = []
    for name, camera in [('agentview', fixed), ('wrist', wrist)]:
        with np.load(path/(name+'_depth.npz')/f'{hand.step:02}.npz', allow_pickle=False) as archive:
            views.append((camera, archive['array']))
    return views


def _direct_moves(path):
    """Match an executed transition to its original command by simulator tick."""
    with (path/'cells.jsonl').open() as stream:
        for row in map(json.loads, stream):
            args = row.get('args') or ()
            if (row.get('op') == 'move' and (row.get('value') or {}).get('steps_used')
                    and len(args) == 6 and args[3] in ('xyz', 'pose', 'delta')
                    and not args[5]):
                yield row['step']


def review_episode(path, fixed, mount):
    """Review the first single-segment move immediately after each measured lift.

    Each prediction uses only the requested target and observations available
    before dispatch. Control ticks identify commands. Frame steps index images.
    """
    direct = set(_direct_moves(path))
    frames = {}
    grasp = None
    ticks = 0
    with (path/'events.jsonl').open() as stream:
        for e in map(json.loads, stream):
            if e['event'] == 'frame':
                frames[e['id']] = SimpleNamespace(**e['state'])
                continue
            if e['event'] != 'transition' or not e['steps']:
                continue
            start = ticks
            ticks += e['steps']
            if e['action'] == 'gripper':
                grasp = (frames[e['after']] if e['gripper_command'] == 1
                         and e['holding'] is True else None)
                continue
            if grasp is None:
                continue
            hand = frames[e['before']]
            if hand.eef_pos[2] - grasp.eef_pos[2] < .04:
                if e['holding'] is not True:
                    grasp = None
                continue
            first, grasp = grasp, None
            target = e['target']
            if start not in direct or len(target) not in (3, 6):
                continue
            dx, dy, dz = np.subtract(target[:3], hand.eef_pos)
            if np.hypot(dx, dy) < max(.04, 2*abs(dz)):
                continue
            row = dict(tick=start, grasp_frame=first.step, lift_frame=hand.step, target=target)
            try:
                payload = estimate_payload((first, _views(path, first, fixed, mount)),
                                           hand, _views(path, hand, fixed, mount))
            except PlanRejected as error:
                yield dict(row, status='insufficient_evidence', detail=str(error))
                continue
            result = review_transfer(payload.samples, payload.obstacles, hand.eef_pos,
                                     so3.measured(hand.eef_quat), target[:3],
                                     target_rotation=so3.hand(target[3:]) if len(target) == 6 else None)
            yield dict(row, **asdict(result))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cameras', type=Path, help='Fixed camera bank used for the episodes')
    parser.add_argument('mount', type=Path, help='Wrist mount used for the episodes')
    parser.add_argument('episodes', nargs='+', type=Path)
    args = parser.parse_args()
    bank = load(args.cameras)
    wrist = WristMount.load(args.mount, 'libero-panda')
    for path in args.episodes:
        info = load(path/'settings.json')
        rig = bank[info['camera_key']]
        fixed = Camera(rig['K'], rig['pose'], 256, 256)
        print(json.dumps(dict(episode=path.name, reviews=list(review_episode(path, fixed, wrist))),
                         allow_nan=False))


if __name__ == '__main__':
    main()
