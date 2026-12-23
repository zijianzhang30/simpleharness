"""Replay recorded public joint observations without loading a simulator or model."""
import argparse
import json
from pathlib import Path

import numpy as np

from simpleharness.adapters.robodojo import robodojo_motion
from simpleharness.adapters.robotwin import robotwin_motion


def verify(chains, episodes):
    errors = []
    files = moving = 0
    for path in sorted(episodes.glob('*/observations.jsonl')):
        if not (path.parent/'result.json').is_file():
            continue
        files += 1
        with path.open() as stream:
            for line in stream:
                state = json.loads(line)['state']
                arms = state.get('arms', state)
                for arm, chain in chains.items():
                    obs = arms[arm]
                    q = obs.get('joints', obs.get('q'))
                    moving += int(np.linalg.norm(q) > .05)
                    tip = chain.grasp_pose(q)[:3, 3]
                    errors.append(np.linalg.norm(tip-obs['xyz'])*1000)
    if not moving or not np.isfinite(errors).all():
        raise ValueError('Need finite observations including non-home joints')
    return dict(files=files, arm_states=len(errors), non_home=moving,
                median_mm=float(np.median(errors)), p99_mm=float(np.percentile(errors, 99)),
                max_mm=float(max(errors)))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('platform', choices=['robodojo','robotwin'])
    cli.add_argument('root', type=Path, help='Native benchmark directory')
    cli.add_argument('episodes', type=Path, help='Parent of the recorded episode directories')
    args = cli.parse_args()
    if args.platform == 'robotwin':
        chains = robotwin_motion.load_chains(args.root/'assets/embodiments/aloha-agilex/config.yml')
    else:
        chains = robodojo_motion.load_chains(args.root/'Assets/Robots/x5/robot_config.yml',
                                            args.root/'env_cfg/robot/dual_x5.yml')
    print(json.dumps(verify(chains, args.episodes), indent=2))


if __name__ == '__main__':
    main()
