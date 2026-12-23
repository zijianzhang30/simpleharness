"""Matched replay checks without either simulator or the external IK dependency."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from tools.aligned.compare_planners import X5Motion, assess, requests, summarize


class PlannerReplay(unittest.TestCase):
    def test_state_is_updated_by_gripper_but_not_previews(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder/'observations.jsonl').write_text('{"state":{"step":0}}\n')
            move = [{'left':[[0,0,.9],None]},None,True,False,0]
            calls = [
                dict(args=[None,{'left':0},False,False,0],value=dict(state=dict(step=6))),
                dict(args=[*move[:3],True,0],value=dict(steps=20)),
                dict(args=move,error='no feasible route'),
                dict(op='act',args=move,step=6,value=dict(state=dict(step=15))),
                dict(op='act',args=[None,None,False,False,2],step=15,value=dict(state=dict(step=17))),
                dict(op='act',args=move,step=17,value=dict(ended=True)),
            ]
            (folder/'calls.jsonl').write_text(''.join(json.dumps(c)+'\n' for c in calls))
            rows = list(requests(folder))
            self.assertEqual([(r[0],r[1]['step']) for r in rows],[(3,6),(4,6),(6,17)])

    def test_platform_reach_is_preserved(self):
        motion = X5Motion.__new__(X5Motion)
        chain = SimpleNamespace(flange=lambda q: np.eye(4),rig=SimpleNamespace(grasp_reach=.145))
        motion.chains = {'left':chain}
        with patch('tools.aligned.compare_planners.x5.plan',return_value='path') as solve:
            self.assertEqual(motion._path('left',np.zeros(6),None,True,False),('path',None))
            self.assertEqual(solve.call_args.args[1]['tcp_offset'],.145)

    def test_independent_table_and_precision_filters(self):
        actions = SimpleNamespace(joints={'left':np.array([[1],[2]])},steps=2,clearance_m=.10)
        targets = {'left':([.0025,0,0],np.eye(3))}
        motion = SimpleNamespace(plan=lambda *a,**kw:SimpleNamespace(actions=actions,targets=targets),
            ik=SimpleNamespace(POS_TOL=.002,ROT_TOL=.017,
                clearance_problems=lambda c,q:['table'] if q[0]==1 else []),
            chains={'left':SimpleNamespace(grasp_pose=lambda q:np.eye(4))})
        self.assertEqual(assess(motion,{'remaining':10},targets,False)['reject'],'table')
        motion.ik.clearance_problems = lambda c,q: []
        self.assertEqual(assess(motion,{'remaining':10},targets,False)['reject'],'precision')

    def test_step_totals_use_common_requests_only(self):
        rows = [dict(run='one',x5=dict(reject=a,steps=x),v2=dict(reject=b,steps=y))
                for a,b,x,y in [(None,None,12,7),('precision',None,3,4),(None,'budget',1,25)]]
        result = summarize(rows)
        self.assertEqual(result['paired'],dict(both=1,x5_only=1,v2_only=1))
        self.assertEqual((result['x5']['total_steps'],result['v2']['total_steps']),(12,7))
