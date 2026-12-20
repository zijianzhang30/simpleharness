"""Check the actual code shipped to the isolated worker and public operations."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from simpleharness import r5
from simpleharness.geometry import Camera
from simpleharness.r5_kinematics import quaternion, rz
from simpleharness.r5_motion import (hand, measured, preview, support,
                                     transform, world)
from test_r5_contact import state


def public_tools():
    code = r5.worker_program()
    result = subprocess.run([sys.executable,'-IBu','-c',code],check=True,
                            input=json.dumps('print(sorted(vars(robo)))')+'\n',
                            text=True,capture_output=True,timeout=20)
    import ast
    return set(ast.literal_eval(json.loads(result.stdout)['output']))


class GeneralProfileTests(unittest.TestCase):
    def test_same_prompt_and_only_general_sources(self):
        tasks = ['L1-03','L2-01','L2-02','L2-05','L3-01','L3-02','L3-03','L3-04']
        with patch.dict(os.environ,dict(R5_GENERAL='1',R5_GRIP='1',R5_ZERO_SHOT='1'),clear=True):
            prompts = {r5.policy_guide(t,False,True,False,True,True) for t in tasks}
            self.assertEqual(prompts,{r5.GENERAL})
            self.assertEqual(r5.worker_modules(),
                             ['geometry','heightmap','r5_kinematics','r5_motion'])
            program = r5.worker_program()
            for name in [*tasks,'shaft_grasps','push_options','presentations','axial(',
                         'approaches(','def rectangle(','r5_pivot','robo.pair','robo.watch']:
                self.assertNotIn(name,program)
                self.assertNotIn(name,r5.GENERAL)
            self.assertEqual(public_tools(), {'state','observe','move','gripper','sync',
                              'axes','orient','reach','route','preview','transform','support'})

    def test_reject_mixed_profiles(self):
        for flag in ('R5_JOINT','R5_PRECISION','R5_CONTACT'):
            with patch.dict(os.environ,{'R5_GENERAL':'1',flag:'1'},clear=True):
                with self.assertRaises(ValueError):
                    r5.worker_program()

    def test_legacy_joint_keeps_prompt_and_apis(self):
        with patch.dict(os.environ,dict(R5_ZERO_SHOT='1',R5_JOINT='1',
                                       R5_PRECISION='1',R5_GRIP='1'),clear=True):
            text = r5.policy_guide('L3-02',True,True,True,True,True)
            self.assertEqual(hashlib.sha256(text.encode()).hexdigest(),
                             '3c8389106292830473a0674e30d931223bef567420b170b90f62afc0242fb49c')
            self.assertTrue({'shaft_grasps','watch','approaches','push_options','axial',
                             'pair','follow','clearance'} <= public_tools())


class GeneralMotionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.geometry = json.loads((Path(r5.__file__).parent/'r5_hand.json').read_bytes())

    def setUp(self):
        self.s = dict(state(),opening={'left':.5,'right':.9})
        self.a = measured(self.s,'left')
        self.b = measured(self.s,'right')

    def test_pair_and_individual_endpoints(self):
        pair = preview(self.geometry,self.s,left=self.a,right=self.b)
        self.assertTrue(pair['passed'])
        self.assertEqual(pair['reachable'],{'left':True,'right':True})
        self.assertEqual(pair['observed_gap_m'],{})
        one = preview(self.geometry,self.s,left=(self.a[0],None))
        self.assertEqual(one['reachable'],{'left':True})
        self.assertAlmostEqual(pair['hand_gap_m'],one['hand_gap_m'])
        overlap = preview(self.geometry,self.s,right=self.a)
        self.assertLess(overlap['hand_gap_m'],0)
        self.assertFalse(overlap['passed'])
        distant = preview(self.geometry,self.s,left=([10,0,1],None))
        self.assertFalse(distant['reachable']['left'])
        self.assertFalse(distant['passed'])
        with self.assertRaises(ValueError):
            preview(self.geometry,self.s)
        with self.assertRaises(ValueError):
            preview(self.geometry,self.s,right=self.a,margin=-1.)

    def test_scene_checks_on_both_proposed_hands(self):
        point = world(hand(self.geometry,'right',.9),self.b)[0,:3]
        obstacles = np.tile(point,(30,1))
        result = preview(self.geometry,self.s,self.a,self.b,obstacles)
        self.assertTrue(result['reachable']['right'])
        self.assertLess(result['observed_gap_m']['right'],0)
        self.assertGreater(result['observed_gap_m']['left'],0)
        self.assertFalse(result['passed'])

    def test_arbitrary_motion_and_observation(self):
        a = ([1,2,3],[1,0,0,0])
        b = ([4,5,6],quaternion(rz(np.pi/2)))
        p = np.array([[2,2,3],[1,3,3]])
        q = transform(p,a,b)
        np.testing.assert_allclose(q,[[4,6,6],[3,5,6]])
        np.testing.assert_allclose(transform(q,b,a),p)
        camera = Camera([[100,0,50],[0,100,50],[0,0,1]],np.eye(4),100,100)
        f = SimpleNamespace(calibration=camera,depth=np.ones((100,100)))
        points = [[0,0,1],[0,0,1],[.01,0,.8],[.05,0,1.2],[0,0,-1],[0,0,np.nan]]
        self.assertEqual(support(points,f),dict(matched=1,cleared=1))
        with self.assertRaises(ValueError):
            support(points,f,tolerance=-.01)
