import json
import os
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from simpleharness import r5, r5_ablation
from simpleharness.r5_objects import Edges, Tracker, Depth


def frame(angle, length=.1):
    x = np.linspace(-.05,.05,500)
    a = np.deg2rad(angle)
    low = np.c_[x, x*0, x*0+.1]
    p = x * (length/.1)
    return SimpleNamespace(xyz=lambda: np.vstack([low,np.c_[p*np.cos(a),p*np.sin(a),x*0+.12]]))


class ObjectTests(unittest.TestCase):
    def test_motion_and_branch(self):
        obj = Edges([-.3,.3,-.3,.3],[.1,.12],.1,.006)
        a = obj.update(frame(0))
        b = obj.update(frame(20))
        c = obj.update(frame(160,.2))
        self.assertEqual(a['yaw_deg'],[0,0])
        self.assertAlmostEqual(b['spread_deg'],20,delta=1)
        self.assertTrue(b['review'])
        self.assertAlmostEqual(c['yaw_deg'][1],70,delta=1)
        json.dumps(c, allow_nan=False)

    def test_missing_breaks_continuity(self):
        obj = Edges([-.3,.3,-.3,.3],[.1,.12],.1,.006)
        obj.update(frame(0))
        gap = obj.update(SimpleNamespace(xyz=lambda: np.empty((0,3))))
        self.assertIsNone(gap['spread_deg'])
        self.assertEqual(obj.update(frame(15))['visual'],'unknown')
        with self.assertRaises(ValueError):
            Edges([0,1,0,1],[.1,.101],.1,.006)

    def test_sensors(self):
        meta=dict(intrinsic_matrix=np.eye(3), extrinsic_matrix=np.diag([1,-1,-1,1]))
        f = Depth([[0,np.nan],[2,1]], 3, meta)
        np.testing.assert_array_equal(f.xyz(), [[0,2,2],[1,1,1]])

    def test_lifecycle(self):
        tracker = Tracker(None,None,None)
        with patch.object(tracker,'frame',return_value=frame(0)):
            ref=tracker.register('track_edges',[[-.3,.3,-.3,.3],[.1,.12],.1,.006])
        self.assertEqual(tracker.after('sync',[],dict(status='rejected')),ref)
        with patch.object(tracker,'frame',side_effect=RuntimeError('no depth')):
            result=tracker.after('sync',[],dict(steps_used=1,status='completed'))
        self.assertEqual(result['visual'],'unknown')
        self.assertIsNone(tracker.edges)
        tracker.arm='left'
        tracker.grasp=lambda f: None
        self.assertEqual(tracker.after('gripper',['left',1],dict(status='completed')),dict(mode='off'))

    def test_worker_rpc(self):
        with patch.dict(os.environ,dict(R5_STAGE='E'),clear=True):
            guide=r5_ablation.guide('E',r5.BASE_PROMPT)
            self.assertTrue(guide.startswith(r5_ablation.guide('C',r5.BASE_PROMPT)))
            self.assertEqual(r5.worker_modules(),r5_ablation.modules('C'))
            program=r5.worker_program()
        source="""robo.track_edges([0,1,0,1],[.5,.6],.2)
robo.track_grasp("right",np.ones(3))
robo.stop_tracking()"""
        lines=[json.dumps(source)]+[json.dumps(dict(value={}))]*3+['']
        out=subprocess.run([sys.executable,'-IBu','-c',program],input='\n'.join(lines),text=True,
                           capture_output=True,check=True,timeout=20)
        events=list(map(json.loads,out.stdout.splitlines()))
        self.assertEqual([v['op'] for v in events],['track_edges','track_grasp','stop_tracking','done'])
        self.assertEqual(events[1]['args'][2],.008)
        self.assertNotIn('sweep',guide)
