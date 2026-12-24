"""Tests for the opt-in LIBERO-Pro motion and paired feedback protocol."""
import json
from types import SimpleNamespace as NS
import unittest

import numpy as np

from simpleharness.adapters.libero import policy, precision
from simpleharness.manipulation import so3
from test_aligned import fixed_script
from test_contact_motion import fixture


class PrecisionMotion(unittest.TestCase):
    def setUp(self):
        self.kit = fixture()
        self.ctrl = policy.Panda(self.kit,50,review_actions=True,contact_motion=True,
                                 precision_motion=True)

    def test_delta_conventions(self):
        s = self.ctrl.current
        path, kind, speed = precision.path(s, ['arm',[.01,0,0,0,.3,0],None,'delta',.4,[]])
        self.assertEqual((kind,speed), ('delta',.4))
        np.testing.assert_allclose(path[0][:3], [.01,0,1])
        np.testing.assert_allclose(so3.hand(path[0][3:]),so3.measured(s.eef_quat) @ so3.exp([0,.3,0]),atol=1e-8)

    def test_reject_invalid_before_motion(self):
        for args in (([0,0,1],None,'delta',1,[[0,0,1]]),
                     ([0,0,1],None,'pose',1,[[0,0,1,0,0]]),
                     ([0,0,np.nan],None,'pose',1,[]),
                     ([0,0,1],None,'pose',0,[]),
                     ([0,0,1],None,'pose',1,[[0,0,1]]*8),
                     ([0,0,0,0,0,4],None,'delta',1,[])):
            with self.assertRaises(ValueError):
                self.ctrl.dispatch('move',['arm',*args])
        self.assertFalse(self.ctrl.paired.history)
        self.assertEqual(self.ctrl.step,0)

    def test_motion_worker_and_previews(self):
        seen=[]
        def preview(points,speed,**opts):
            seen.append((points,speed,opts))
            return dict(ok=True,planned_steps=4)
        self.kit._contact_preview=preview
        def reply(packet,images,deadline):
            json.dumps(packet,allow_nan=False)
            if packet['turn']==1:
                self.assertTrue(packet['capabilities']['precision_motion'])
                self.assertIn('jaw_axis',packet['state']['arm'])
                return """assert robo.move(delta=[.005,0,0],speed=.4,preview=True).ok
assert robo.move(pose=[.1,0,1,0,0],via=[[.05,0,1,0,0]],preview=True).ok
assert robo.move('arm',[.1,0,1],rot=[1,0,0,0],preview=True).ok
assert not memory
print('ready')"""
            self.assertIn('ready',packet['output'])
            self.assertFalse(packet['measured_actions'])
            return 'FINISH'
        result=policy.run(self.kit,'verify',reply,lambda row:None,control_budget=50,
                          turns=2,seconds=30,camera_source='test',spawn=fixed_script,
                          review_actions=True,contact_motion=True,precision_motion=True)
        self.assertEqual(result['step'],0)
        self.assertEqual(len(seen),3)
        self.assertTrue(seen[0][2]['relative'])
        self.assertEqual(len(seen[1][0]),2)
        self.assertEqual(len(seen[2][0][0]),6)

    def test_stall_pair_is_fresh_and_sent_once(self):
        ctrl=self.ctrl
        ctrl.capture()
        start=ctrl.frame('wrist').id
        self.kit.robo.step=1
        self.kit.robo.pos[0]=.02
        self.kit.robo.ticks=4
        ctrl.frames.clear()
        ctrl.current=ctrl.robot.state()
        r=NS(action='move',status='stalled',steps=4,error=None,terminated=False,
             truncated=False,control_steps_left=46,actual_delta=(.02,0,0),before=start,
             after=ctrl.frame('wrist').id,target=(.08,0,1),id=0,holding=None,
             tolerance_m=.012,opening_m=.08,relative=True)
        ctrl.paired.record(r,0,'stalled')
        frames=ctrl.capture()
        self.assertEqual(list(frames),['agentview','wrist','before_agentview','before_wrist'])
        packet={}
        ctrl.enrich(packet,None)
        self.assertEqual(packet['review']['actual_xyz_mm'],[20,0,0])
        self.assertEqual(len(packet['measured_actions']),1)
        self.assertEqual(len(ctrl.capture()),2)
        ctrl.paired.record(NS(**{**vars(r),'steps':0}),4,'rejected')
        self.assertEqual(len(ctrl.paired.history),1)

    def test_delta_reaches_native_controller_and_history_filters_zero_steps(self):
        kit=self.kit
        seen=[]
        def move(**options):
            seen.append(options)
            n=len(seen)
            if n==1:
                kit.robo.ticks+=3
                kit.robo.step+=1
                kit.robo.pos[0]+=.009
            return NS(actual_delta=(.009 if n==1 else 0.,0.,0.),steps=3 if n==1 else 0,
                      tolerance_m=.002,holding=None,control_steps_left=47,action='move',
                      status='reached' if n==1 else 'ik_unverified',ok=n==1,
                      target=(.01,0,1),relative=True,opening_m=.08,error_m=.001)
        kit._globals['robo'].move=move
        def reply(packet,images,deadline):
            if packet['turn']==1:
                return """assert robo.move(delta=[.01,0,0],speed=.4).ok
assert not robo.move(delta=[.02,0,0]).ok
assert len(memory)==1
print('passed')"""
            self.assertIn('passed',packet['output'])
            self.assertEqual(len(packet['measured_actions']),1)
            self.assertEqual(packet['state']['step'],3)
            return 'FINISH'
        policy.run(kit,'verify',reply,lambda row:None,control_budget=50,turns=2,
                   seconds=30,camera_source='test',spawn=fixed_script,
                   review_actions=True,contact_motion=True,precision_motion=True)
        self.assertEqual(seen[0],dict(delta=[.01,0,0],speed=.4))
