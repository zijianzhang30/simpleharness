"""Replan old open-hand prefixes, with the original FK and directed-axis checks."""
import json
from pathlib import Path
import sys

import numpy as np

from simpleharness.manipulation.aligned_motion import HexaMotion
from simpleharness.adapters.robodojo.robodojo_motion import load_chains
from simpleharness.manipulation.x5 import ARMS, orientation


def replay(root, episodes):
    config = root/'bench/Assets/Robots/x5/robot_config.yml'
    chains = load_chains(config,root/'bench/env_cfg/robot/dual_x5.yml')
    motion = HexaMotion('robodojo')
    for episode in episodes:
        folder = root/'episodes'/episode
        with (folder/'observations.jsonl').open() as f:
            start = json.loads(next(f))['state']
        with (folder/'actions.jsonl').open() as f:
            actions = [json.loads(next(f))['action'] for _ in range(30)]
        paths = {a:np.array([cmd[a+'_arm_joint_state'] for cmd in actions]) for a in ARMS}
        if not any(abs(p[-1,4])>3 for p in paths.values()):
            continue
        if any(not np.allclose(paths[a],np.linspace(start[a]['q'],paths[a][-1],31)[1:],atol=1e-5)
               or any(abs(cmd[a+'_ee_joint_state'][0]-1)>.001 for cmd in actions) for a in ARMS):
            continue
        targets = {}
        for a,path in paths.items():
            if np.max(abs(path[-1]-start[a]['q'])) <= .001:
                continue
            tcp = chains[a].grasp_pose(path[-1])
            yaw = np.arctan2(tcp[1,1],tcp[0,1])
            rot = yaw if np.allclose(orientation(yaw),tcp[:3,:3],atol=.003) else tcp[:3,:3]
            targets[a] = (tcp[:3,3],rot)
        row = dict(episode=episode,before=30)
        try:
            plan = motion.plan(start,targets,{},start['remaining'])
        except ValueError as error:
            alt = motion.tilts(start,targets,start['remaining'],[-5,-10,-20,-30,-40,-45,5,15])
            yield dict(row,planned=None,reason=str(error),tilted_steps=alt and alt['steps'],
                       tilt_deg=alt and alt['tilt_deg'])
            continue
        max_mm = 0.
        for a,(p,r) in plan.targets.items():
            pose = motion.chains[a].grasp_pose(plan.actions.joints[a][-1])
            max_mm = max(max_mm,np.linalg.norm(pose[:3,3]-p)*1000)
        yield dict(row,planned=plan.actions.steps,mm_error=round(float(max_mm),3))


if __name__ == '__main__':
    print(json.dumps(list(replay(Path(sys.argv[1]),sys.argv[2:])),indent=2))
