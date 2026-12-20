import json
import os
from pathlib import Path
from unittest.mock import patch
import unittest
import numpy as np

from simpleharness import r5
from simpleharness.r5_dual import Pair, prepare
from simpleharness.r5_coord import matches
from simpleharness.r5_posture import Posture
from test_r5_general import public_tools
import test_r5_constraint as previous


class PostureTests(unittest.TestCase):
    def setUp(self):
        path = Path(r5.__file__).parent
        self.g = json.loads((path/'r5_hand.json').read_text())
        self.body = json.loads((path/'r5_body.json').read_text())
        self.h = dict(self.g,body=self.body)
        fixed = previous.ConstraintTests()
        fixed.setUp()
        self.s = fixed.s
        self.p = Pair(self.h,self.s)

    def test_endpoint_and_invalid_inputs(self):
        poses = [(self.p.left[0],self.p.left[1])]
        r = self.p.posture.check('left',*poses[0])
        self.assertGreater(r['branches'],0)
        with self.assertRaises(ValueError):
            self.p.posture.check('right',[0,np.nan,0])
        self.assertFalse(self.p.posture.check('left',[10,10,10])['passed'])

    def test_immersed_arm(self):
        model = Posture(self.body,self.g,self.s)
        # Translation and orientation from a real, previously rejected public goal.
        bad = ([.28701183897439114,1.3327825096617176,.996936720044365],
               [0.4412844764826965, 0.0699860190728705, -0.25384112595829167, -0.857866336163129])
        self.assertTrue(Pair(self.g,self.s).check(left=bad).passed)
        self.assertFalse(self.p.check(left=bad).passed)
        self.assertIn('below_mount',model.check('left',*bad)['reasons'])
        _,info = prepare(self.h,self.s,'move',['left',*bad],False)
        self.assertIn('left_below_mount',info['reasons'])
        self.assertFalse(info['passed'])
        self.assertEqual(matches(self.p,[bad],[self.p.right]).count,0)

    def test_worker_surface(self):
        with patch.dict(os.environ,{'R5_STAGE':'G'},clear=True):
            old = public_tools()
        with patch.dict(os.environ,{'R5_STAGE':'H'},clear=True):
            self.assertEqual(public_tools(),old|{'posture','pinch'})
            self.assertLess(len(r5.worker_program().encode()),131072)
            self.assertEqual(len({r5.policy_guide(t,False,True,False,True,False)
                               for t in ('L2-05','L3-01','L3-02','L3-03')}),1)
