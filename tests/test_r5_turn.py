import copy
import json
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
from simpleharness import r5
from simpleharness.r5_kinematics import Reach, matrix, quaternion, rotation
from simpleharness.r5_turn import bind_turn
from test_r5_general import public_tools
import test_r5_constraint as previous


class TurnTests(unittest.TestCase):
    def setUp(self):
        fixed = previous.ConstraintTests()
        fixed.setUp()
        self.s, self.line = fixed.s, fixed.c
        self.calls, self.events = [], []
        self.effect = lambda: None
        self.robot = SimpleNamespace(state=lambda:copy.deepcopy(self.s),move=self.arrive)
        geometry = json.loads(Path(r5.__file__).with_name('r5_hand.json').read_text())
        bind_turn(self.robot,geometry,self.events.append)

    def arrive(self,arm,p,q):
        self.calls.append((arm,p,q))
        self.assertEqual(arm,'left')
        self.s['joints_rad'][arm] = Reach(self.s,arm).check(p,q)
        self.s['tcp'][arm] = dict(xyz=p,quat_wxyz=q)
        self.s['decisions'] += 1
        self.effect()
        return SimpleNamespace(status='completed',ok=True)

    def stroke(self,execute=True):
        return self.robot.turn('left',**self.line,deg=32,rise=.0006,execute=execute)

    def test_preview_and_options_do_not_dispatch(self):
        preview = self.stroke(False)
        self.assertGreater(preview['segments'],1)
        self.assertTrue(preview['passed'])
        left = self.s['tcp']['left']
        poses = [([10,10,10],left['quat_wxyz']),(left['xyz'],left['quat_wxyz'])]
        options = self.robot.turn_options('left',poses,**self.line,deg=32,rise=.0006)
        self.assertEqual([i['index'] for i in options],[1])
        self.assertEqual(options[0]['segments'],preview['segments'])
        self.assertFalse(self.calls)
        self.s['decisions'] = 59
        self.assertFalse(self.stroke()['ok'])
        self.assertFalse(self.calls)

    def test_extended_motion_budget(self):
        self.s.update(decisions=60, max_decisions=120)
        self.assertTrue(self.stroke(False)['passed'])
        self.s['decisions'] = 119
        self.assertFalse(self.stroke()['ok'])
        self.assertFalse(self.calls)

    def test_follows_reference(self):
        p,q = Reach(self.s,'left').arc(self.line['pivot'],self.line['axis'],32,.0006)
        dr = rotation([0,0,1],.004)
        shift = np.array([.00025,-.00015,.00005])
        fixed = self.s['tcp']['right']
        x = fixed['xyz'] - dr@fixed['xyz'] + shift
        def drift():
            if len(self.calls)==1:
                fixed['xyz'] = fixed['xyz']+shift
                fixed['quat_wxyz'] = quaternion(dr@matrix(fixed['quat_wxyz']))
        self.effect = drift
        t = self.stroke()
        self.assertTrue(t['ok'],t)
        self.assertGreater(len(self.calls),1)
        self.assertAlmostEqual(t['relative_tcp_deg'],32)
        self.assertAlmostEqual(t['relative_tcp_rise_m'],.0006)
        np.testing.assert_allclose(self.calls[-1][1],dr@p+x,atol=1e-8)
        np.testing.assert_allclose(matrix(self.calls[-1][2]),dr@matrix(q))
        json.dumps(self.events,allow_nan=False)

    def test_load_loss(self):
        self.effect = lambda: self.s['opening'].update(right=.002)
        t = self.stroke()
        self.assertEqual(t['reason'],'jaw_change')
        self.assertFalse(t['ok'])
        self.assertEqual(len(self.calls),1)

    def test_anchor_drift(self):
        def slip():
            self.s['tcp']['right']['xyz'][1] += .009
        self.effect = slip
        self.assertEqual(self.stroke()['reason'],'anchor_drift')
        self.assertEqual(len(self.calls),1)

    def test_pose_error(self):
        def miss():
            self.s['tcp']['left']['xyz'][1] += .008
        self.effect = miss
        self.assertEqual(self.stroke()['reason'],'relative_deviation')
        self.assertEqual(len(self.calls),1)

    def test_rejected(self):
        self.robot.move = lambda *a: SimpleNamespace(ok=False,status='rejected')
        outcome = self.stroke()
        self.assertFalse(outcome['ok'])
        self.assertEqual(outcome['completed'],0)
        self.assertEqual(outcome['reason'],'rejected')

    def test_bad_inputs(self):
        for kwargs in [dict(deg=180),dict(deg=0),dict(deg=np.nan),dict(deg=40,rise=np.inf),
                       dict(deg=40,tolerance=-.002),dict(deg=42,execute='False')]:
            with self.assertRaises(ValueError):
                self.robot.turn('left',**self.line,**kwargs)
        self.assertFalse(self.calls)

    def test_no_task_dependency(self):
        with patch.dict(os.environ,{'R5_STAGE':'F'},clear=True):
            original = public_tools()
        with patch.dict(os.environ,{'R5_STAGE':'G'},clear=True):
            self.assertEqual(public_tools(),original|{'turn','turn_options'})
            guide = {r5.policy_guide(k,False,True,False,True,False)
                     for k in ('L3-03','L3-02','L3-01','L2-05')}
            self.assertEqual(len(guide),1)
            self.assertLess(len(r5.worker_program().encode()),131072)
            for word in ('L3-02','L3-03','nut_held','studmax','shaft_grasps','rotation_witness'):
                self.assertNotIn(word,guide.copy().pop()+r5.worker_program())
