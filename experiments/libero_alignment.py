"""Refine a previously calibrated LIBERO rig from recorded metric RGB-D episodes.

Run with python -m experiments.libero_alignment plan.json new_output_directory.
Only depth, measured end-effector poses and camera identity enter the fit.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from experiments.libero_regression import digest, load
from simpleharness.perception.depth_alignment import DepthPair, refine_depth
from simpleharness.perception.geometry import Camera
from simpleharness.perception.wrist_calibration import WristMount


def samples(episodes, partition, used, sources):
    for episode in episodes:
        settings = load(episode/'settings.json')
        identity = settings['settled_sha256']
        if not identity or identity in used or digest(episode/'settled-state.json') != identity:
            raise ValueError('Duplicate initial state or changed reset')
        used.add(identity)
        states = load(episode/'states.json')['steps']
        if len(states) < 2:
            raise ValueError('No motion frames')
        # Use a bounded set of exposures and omit the common reset pose.
        indices = np.unique(np.linspace(1, len(states)-1, 6, dtype=int))
        provenance = dict(partition=partition, rig=settings['camera_key'], frames=indices.tolist(),
                          state_log=digest(episode/'states.json'), depths=[])
        sources[identity] = provenance
        for i in indices:
            if states[i]['step_idx'] != i:
                raise ValueError('Depth and proprioception indices differ')
            s = states[i]['state']
            values = []
            for view in ('agentview', 'wrist'):
                path = episode/(view+'_depth.npz')/f'{i:02}.npz'
                with np.load(path, allow_pickle=False) as data:
                    values.append(data['array'])
                provenance['depths'].append(digest(path))
            yield DepthPair(f'{identity}/{i}', settings['camera_key'], s['robot0_eef_pos'],
                            s['robot0_eef_quat'], *values)


def run(plan, output):
    spec = load(plan)
    root = plan.resolve().parent
    fixed = {name: Camera(c['K'], c['pose'], 256, 256) for name, c in spec['fixed'].items()}
    mount = WristMount.load(root/spec['mount'], 'libero-panda')
    used, sources = set(), {}

    def pairs(partition):
        return samples([root/p for p in spec[partition]], partition, used, sources)

    result = refine_depth(fixed, mount, pairs('training'), pairs('checks'))
    output.mkdir(parents=True, exist_ok=False)
    result.wrist.save(output/'mount.json', 'libero-panda')
    cameras = {k: dict(K=c.intrinsics.tolist(), pose=c.camera_to_world.tolist())
               for k, c in result.fixed.items()}
    (output/'cameras.json').write_text(json.dumps(cameras, indent=2, allow_nan=False))
    audit = dict(plan_sha256=digest(plan), mount_sha256=digest(root/spec['mount']),
                 sources=sources, support=result.support, checks=result.checks,
                 outputs={f: digest(output/f) for f in ('mount.json', 'cameras.json')})
    (output/'report.json').write_text(json.dumps(audit, indent=2, allow_nan=False))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('plan', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    print(run(args.plan, args.output).checks)
