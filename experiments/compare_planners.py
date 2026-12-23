"""Offline matched replay of motion requests. No simulator, policy or robot commands.

Run from the project root with the pinned HexaShell package on PYTHONPATH.
Pass a campaign directory containing episodes/ and its client status.json.
Each request restarts from logged observations, never the preceding prediction.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

from simpleharness.manipulation import x5
from simpleharness.manipulation.aligned_motion import HexaMotion
from simpleharness.manipulation import RouteError


class X5Motion(HexaMotion):
    """Swap only the single-arm solver and timing, keeping the same route selector."""
    def _path(self, arm, q, pose, linear, empty):
        chain = self.chains[arm]
        raw = dict(joints=q, flange=chain.flange(q), tcp_offset=chain.rig.grasp_reach)
        try:
            path = x5.plan(chain, raw, pose, linear)
        except ValueError as exc:
            if 'IK unreachable' in str(exc):
                return None, 'ik'
            if 'joint discontinuity' in str(exc):
                return None, 'discontinuous'
            if 'outside the arm workspace' in str(exc):
                return None, 'workspace'
            raise
        return path, None


def assess(motion, state, poses, linear):
    try:
        plan = motion.plan(state, poses, {}, state['remaining'], linear=linear)
    except RouteError as exc:
        return dict(reject=exc.reason, issues={a:sorted(v) for a,v in exc.failures.items()})
    pos, rot, table = [], [], set()
    for arm,(point,target) in plan.targets.items():
        chain = motion.chains[arm]
        path = plan.actions.joints[arm]
        for q in path:
            table.update(motion.ik.clearance_problems(chain,q))
        final = chain.grasp_pose(path[-1])
        pos.append(np.linalg.norm(final[:3,3]-point))
        rot.append(Rotation.from_matrix(final[:3,:3] @ target.T).magnitude())
    # Independently recheck the selected, synchronized commands under both backends.
    reject = None
    if table:
        reject = 'table'
    elif max(pos)>motion.ik.POS_TOL or max(rot)>motion.ik.ROT_TOL:
        reject = 'precision'
    return dict(steps=plan.actions.steps, reject=reject, table=sorted(table),
                mm=max(pos)*1000, deg=np.degrees(max(rot)), gap=plan.actions.clearance_m)


def requests(folder):
    with (folder/'observations.jsonl').open() as observations:
        state = json.loads(next(observations))['state']
    with (folder/'calls.jsonl').open() as stream:
        for number,row in enumerate(map(json.loads,stream),1):
            args = row.get('args',[])
            value = row.get('value')
            if row.get('op','act')=='act' and len(args)==5:
                poses,grips,linear,preview,wait = args
                if poses and not (grips or preview or wait):
                    assert row.get('step',state['step'])==state['step'], (folder,number)
                    if 'provide closing yaw' not in row.get('error',''):
                        yield number,state,poses,linear,row.get('error')
            # Older RoboTwin calls have no op tag or step. Update after all
            # motions, including grasp, wait and the feedback profile's routes.
            if isinstance(value,dict) and 'state' in value:
                state = value['state']


def replay(job):
    folder,bench,task,success = job
    planners = None
    rows = []
    for number,state,poses,linear,original_error in requests(folder):
        if planners is None:
            z = state.get('table',{}).get('z')
            planners = [cls(bench,z) for cls in (X5Motion,HexaMotion)]
        for arm in x5.ARMS:
            fk = planners[0].chains[arm].grasp_pose(np.array(state[arm]['q']))
            if np.linalg.norm(fk[:3,3] - state[arm]['xyz']) > .0002:
                raise ValueError(f'FK mismatch {folder} {number} {arm}')
        old,new = [assess(m,state,poses,linear) for m in planners]
        rows.append(dict(run=folder.name,task=task,success=success,line=number,step=state['step'],
                         remaining=state['remaining'],linear=linear,arms=list(poses),
                         z=z,original_error=original_error,x5=old,v2=new))
    return rows


def summarize(rows):
    counts = Counter()
    common = []
    for row in rows:
        x,y = (row[k]['reject'] is None for k in ('x5','v2'))
        counts['both' if x and y else 'x5_only' if x else 'v2_only' if y else 'neither'] += 1
        if x and y:
            common.append(row)
    summary = dict(requests=len(rows),episodes=len(set(r['run'] for r in rows)),paired=counts)
    for k in ('x5','v2'):
        steps = [r[k]['steps'] for r in common]
        summary[k] = dict(reasons=Counter(r[k]['reject'] or 'pass' for r in rows),
                          total_steps=sum(steps),median_steps=float(np.median(steps)) if steps else None)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('campaign',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--logs',type=Path,help='directory containing episode folders')
    parser.add_argument('--workers',type=int,default=4)
    args = parser.parse_args()
    bench = args.campaign.name.split('-')[0].rstrip('0123456789')
    jobs = []
    for item in json.loads((args.campaign/'status.json').read_text()):
        if item['state']!='valid':
            continue
        folder = (args.logs or args.campaign/'episodes')/item['run']
        if not folder.exists() and args.campaign.name=='robotwin-feedback160-20261220':
            folder = args.campaign.parent/'robotwin-feedback-20261220/episodes'/item['run']
        jobs.append((folder,bench,item['task'],item['success']))
    rows = []
    with args.output.open('x') as stream, ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i,batch in enumerate(pool.map(replay,jobs),1):
            rows.extend(batch)
            for row in batch:
                print(json.dumps(row,allow_nan=False),file=stream)
            stream.flush()
            if i%25==0:
                print(i,len(rows),file=sys.stderr,flush=True)
    print(json.dumps(summarize(rows),indent=2))


if __name__=='__main__':
    main()
