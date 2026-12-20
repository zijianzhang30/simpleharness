"""Offline checks of measured-state planning and independent motion estimates."""
import json
import os
import unittest
from unittest.mock import patch

import numpy as np

from simpleharness import r5
from simpleharness.r5_coord import _envelope, _gap, matches, regions
from simpleharness.r5_dual import Pair
from simpleharness.r5_motion import separation
from test_r5_contact import state
from test_r5_general import public_tools


class CoordinationTests(unittest.TestCase):
    def setUp(self):
        geo = json.loads((r5.ROOT/'simpleharness/r5_hand.json').read_text())
        self.p = Pair(geo,dict(state(),opening={'left':.4,'right':.8}))

    def test_profile(self):
        with patch.dict(os.environ,{'R5_COORD':'1'},clear=True):
            self.assertTrue({'matches','regions','dual','pair'} <= public_tools())
            self.assertEqual(r5.worker_modules()[-2:],['r5_dual','r5_coord'])
            for task in ('L3-02','L3-03'):
                guide = r5.policy_guide(task,False,True,False,True,True)
                self.assertEqual(guide,r5.GENERAL+r5.DUAL_REFERENCE+r5.COORD_REFERENCE)
                self.assertNotIn(task,r5.worker_program()+guide)

    def test_matches_and_eligibility(self):
        p = self.p
        bad = ([2,2,2],None)
        left = [bad,p.left,p.right]
        right = [p.right,bad]
        result = matches(p,left,right,first='right')
        self.assertEqual(result.left_counts,[0,1,0])
        self.assertEqual(result.right_counts,[1,0])
        self.assertEqual(result.count,1)
        v, = result.options
        self.assertEqual((v.i,v.j),(1,0))
        self.assertTrue(p.check(v.left,v.right).passed)
        shifted = matches(p,[p.left],[p.right],first='left',shift=(0,0,.001),
                          openings={'left':.25})
        np.testing.assert_allclose(shifted.options[0].right[0],p.right[0]+[0,0,.001])
        for kw in [dict(openings={'right':1.1}),dict(shift=[1,0,0]),dict(margin=-.1)]:
            with self.assertRaises(ValueError):
                matches(p,[p.left],[p.right],**kw)

    def test_gap_culling(self):
        rng = np.random.default_rng(83)
        for _ in range(80):
            a,b = rng.random((2,45,4))
            a[:,3] *= .06
            b[:,3] *= .09
            self.assertAlmostEqual(_gap(_envelope(a),_envelope(b),.02),
                                   min(.02,separation(a,b),separation(b,a)))

    def test_independent_angles_and_missing_regions(self):
        x,y = np.mgrid[-.08:.08:.001,-.06:.06:.001]
        def tile(deg,shift=0):
            c,s = np.cos(np.deg2rad(deg)),np.sin(np.deg2rad(deg))
            return np.stack((x*c-y*s+shift,x*s+y*c,0*x+.1),axis=-1)
        before = regions(dict(a=tile(39),b=tile(9)))
        now = regions(dict(a=tile(58,.03),b=tile(-7),c=np.empty((0,3))),before)
        self.assertAlmostEqual(now['a'].dyaw_deg,19,delta=1)
        self.assertAlmostEqual(now['b']['dyaw_deg'],-16,delta=1)
        self.assertAlmostEqual(now['a'].delta[0],.03,delta=.002)
        self.assertIsNone(now['c'].yaw_deg)
        self.assertIsNone(regions({'a':tile(39)}, {'a':now['c']})['a'].dyaw_deg)

    def test_worker_round_trip(self):
        import subprocess
        import sys
        with patch.dict(os.environ,{'R5_COORD':'1'},clear=True):
            program = r5.worker_program()
        commands = """s = robo.pair()
m = robo.matches([s.left],[s.right],first='left',shift=[0,0,.001])
print(m.count,m.options[0].i,m.options[0].j)
x,y = np.mgrid[-.08:.08:.002,-.05:.05:.002]
a = np.stack([x,y,x*0],axis=-1)
first = robo.regions({'a':a})
second = robo.regions({'a':a+[.02,0,0]},first)
print(round(second['a'].delta[0],3),second['a'].dyaw_deg)
"""
        packet = json.dumps(dict(value=self.p._state),default=lambda x:x.tolist())
        result = subprocess.run([sys.executable,'-IBu','-c',program],check=True,
                                input='\n'.join([json.dumps(commands),packet,packet,'']),
                                text=True,capture_output=True,timeout=20)
        responses = list(map(json.loads,result.stdout.splitlines()))
        self.assertEqual([r['op'] for r in responses],['state','state','done'])
        self.assertEqual(responses[-1]['output'].splitlines(),['1 0 0','0.02 0.0'])
