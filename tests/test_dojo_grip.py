"""No simulator, model or network. Use the public X5 action/observation format."""
import unittest

import numpy as np

from simpleharness.dojo_grip import GripController, GripSession, GripTracker
from simpleharness.x5 import ARMS
from tools.aligned.campaign import identity, validate_shared
from tools.aligned.dojo.grip import run
from test_aligned import Stub, fixed_script


class Native:
    step_lim = 120

    def __init__(self):
        self.take_action_cnt = [0]
        self.actions = []
        self.applied = dict.fromkeys(ARMS, .31)
        self.state = {}
        for a,x in zip(ARMS,(-.2,.2)):
            self.state[a+'_arm_joint_state'] = [x,0,.8,0,0,0]
            self.state[a+'_ee_joint_state'] = [1.]

    def take_action(self, action):
        self.actions.append(action)
        self.take_action_cnt[0] += 1
        self.state = dict(action)
        for a in ARMS:
            key = a+'_ee_joint_state'
            if action[key][0] == 0:
                self.state[key] = [self.applied[a]]

    def is_episode_end(self):
        return False

    def get_obs(self):
        view = dict(color=np.zeros((24,32,3),np.uint8),intrinsic_matrix=np.eye(3),
                    extrinsic_matrix=np.eye(4))
        return dict(state=self.state,vision=dict.fromkeys(
            ['cam_head','cam_left_wrist','cam_right_wrist'],view))


class GripTests(unittest.TestCase):
    def setUp(self):
        self.env = Native()
        self.src = GripSession(self.env,{})
        self.ctrl = GripController(self.src,Stub())

    def grip(self,**goals):
        return self.ctrl.dispatch('act',[None,goals,False,False,0])

    def test_clipping_calibration_and_settling(self):
        t = GripTracker()
        self.assertAlmostEqual(t.observe(1.,1.)['gap_estimate_m'],.0887)
        for value in (.9,.65,.4,.30890911784436964):
            self.assertIsNone(t.observe(0,value)['holding_estimate'])
        obs = t.observe(0,.31)
        self.assertAlmostEqual(obs['gap_estimate_m'],.03578)
        self.assertIs(obs['holding_estimate'],True)
        self.assertIsNone(t.observe(0,.82)['holding_estimate'])
        self.assertFalse(t.observe(1,.7)['suspected_slip'])
        for _ in range(2):
            self.assertIsNone(t.observe(.05,.05)['holding_estimate'])
        with self.assertRaises(ValueError):
            t.observe(0,float('nan'))

    def test_feedback_and_targets(self):
        state = self.grip(left=0)['state']
        self.assertEqual(state['grip']['left'],'estimated_contact')
        self.assertEqual(state['left']['command'],0)
        self.assertEqual(state['left']['applied_command'],.31)
        self.assertIsNone(state['left']['gap'])
        self.assertFalse(self.ctrl.hands['left'].measured)
        self.grip(right=0)
        self.assertTrue(all(x['left_ee_joint_state']==[0] for x in self.env.actions))
        with self.assertRaises(ValueError):
            self.ctrl.dispatch('carry',[[0,0,.9],None,False,False])
        self.assertTrue(self.ctrl.dispatch('release',['right',True,False])['ok'])
        self.assertFalse(self.ctrl.state()['right']['suspected_slip'])

    def test_empty_support(self):
        self.env.applied['left'] = 0.
        state = self.grip(left=0,right=0)['state']
        self.assertIs(state['left']['holding_estimate'],False)
        self.assertEqual(state['grip']['left'],'estimated_empty')
        with self.assertRaisesRegex(ValueError,'estimated_empty'):
            self.ctrl.dispatch('release',['right',True,False])

    def test_slip_blocks_same_turn_then_allows_recovery(self):
        self.grip(left=0,right=0)
        self.env.applied['left'] = .17
        row = self.ctrl.dispatch('carry',[[0,0,.9],None,True,False])
        self.assertEqual(row['steps_used'],1)
        self.assertEqual(row['stopped'],'left_suspected_slip')
        self.assertEqual(row['state']['last_event']['step'],4)
        self.env.applied['left'] = .31
        self.ctrl.state()
        self.ctrl.dispatch('act',[None,{'right':1},False,True,0])
        with self.assertRaisesRegex(ValueError,'next turn'):
            self.grip(right=1)
        with self.assertRaisesRegex(ValueError,'next turn'):
            self.ctrl.dispatch('act',[None,None,False,False,2])
        self.assertEqual(self.src.step,4)
        packet = {}
        self.ctrl.enrich(packet,None)
        self.assertEqual(packet['slip_stop'],['left'])
        self.ctrl.dispatch('act',[None,None,False,False,2])
        self.assertTrue(self.ctrl.state()['left']['suspected_slip'])
        with self.assertRaises(ValueError):
            self.ctrl.dispatch('release',['right',True,False])
        self.assertFalse(self.grip(left=1)['state']['left']['suspected_slip'])
        with self.assertRaises(ValueError):
            self.ctrl.dispatch('release',['right',True,False])
        self.grip(left=0)
        self.assertTrue(self.ctrl.dispatch('release',['right',True,False])['ok'])

    def test_dual_slip_reopens_independently_and_detects_second_loss(self):
        self.grip(left=0,right=0)
        for _ in range(2):
            self.env.applied.update(left=0.,right=0.)
            row = self.ctrl.dispatch('act',[None,None,False,False,5])
            self.assertEqual(row['steps_used'],1)
            self.assertEqual(set(row['grip'].values()),{'suspected_slip'})
            packet = {}
            self.ctrl.enrich(packet,None)
            self.assertEqual(packet['slip_stop'],['left','right'])
            self.assertTrue(self.grip(left=1)['state']['right']['suspected_slip'])
            self.assertTrue(self.grip(right=1)['ok'])
            self.env.applied.update(left=.16,right=.16)
            row = self.grip(left=0,right=0)
            self.assertEqual(set(row['grip'].values()),{'estimated_contact'})

    def test_worker_slip_skips_cell_and_resumes_with_new_images(self):
        def reply(packet,images,deadline):
            if packet['turn']==1:
                return "robo.act(grips={'left':0,'right':0})"
            if packet['turn']==2:
                self.env.applied.update(left=0.,right=0.)
                return """robo.carry([0,0,.9],verified=True,preview=False)
robo.gripper('left',1)
"""
            if packet['turn']==3:
                self.assertIn('Motion stopped',packet['output'])
                self.assertEqual(packet['slip_stop'],['left','right'])
                self.assertEqual(self.src.step,4)
                self.env.applied.update(left=.16,right=.16)
                return """assert memory[-1].stopped.endswith('_suspected_slip')
robo.act(grips={'left':1,'right':1})
robo.act(grips={'left':0,'right':0})"""
            self.assertNotIn('slip_stop',packet)
            self.assertEqual(set(packet['state']['grip'].values()),{'estimated_contact'})
            return 'FINISH'
        calls = []
        result = run(self.src,'recover',reply,calls.append,backend=Stub(),spawn=fixed_script)
        self.assertEqual(result['turns'],4)
        self.assertEqual([c['op'] for c in calls],['act','carry','act','act'])

    def test_idle_hand_loses_contact(self):
        self.grip(left=0,right=0)
        self.env.applied['right'] = 0.
        row = self.ctrl.dispatch('act',[{'left':([-.2,0,.9],None)},None,False,False,0])
        self.assertEqual(row['stopped'],'right_suspected_slip')
        self.assertEqual(row['steps_used'],1)

    def test_visually_verified_support_disappears_during_release(self):
        self.grip(right=0)
        self.src.targets = dict(left=0.,right=0.)
        self.env.state['left_ee_joint_state'] = [.31]
        self.env.take_action_cnt[0] += 1
        self.assertIsNone(self.ctrl.state()['left']['holding_estimate'])
        self.env.applied['left'] = 0.
        result = self.ctrl.dispatch('release',['right',True,False])
        self.assertEqual(result['stopped'],'left_suspected_slip')
        self.assertTrue(result['state']['left']['suspected_slip'])

    def test_repeated_reads_and_preview(self):
        self.ctrl.dispatch('act',[None,None,False,False,1])
        self.src.targets = dict(left=0.,right=1.)
        self.env.state['left_ee_joint_state'] = [.31]
        self.env.take_action_cnt[0] += 1
        for _ in range(3):
            self.assertIsNone(self.ctrl.state()['left']['holding_estimate'])
            self.ctrl.dispatch('act',[None,{'left':1},False,True,0])
        self.assertEqual(self.src.step,2)
        self.assertTrue(self.ctrl.dispatch('act',[None,None,False,False,1])['state']['left']['holding_estimate'])

    def test_worker_and_profile(self):
        def reply(packet,images,deadline):
            self.assertFalse(packet['capabilities']['grip_measured'])
            self.assertTrue(packet['capabilities']['grip_estimated'])
            if packet['turn']==1:
                self.assertIn('gap_estimate_m',packet['api'])
                return "robo.gripper('left',0)\nprint(robo.state()['left']['holding_estimate'])"
            self.assertEqual(packet['output'],'True\n')
            return 'FINISH'
        row = run(self.src,'fixed test',reply,lambda row:None,backend=Stub(),spawn=fixed_script)
        self.assertEqual(row['reason'],'finish')
        self.assertNotEqual(row['adapter_sha256'],identity('robodojo')['adapter_sha256'])
        receipt = dict(row,motion='hexashell-v2',step_limit=120)
        validate_shared('robodojo',receipt,True)
        with self.assertRaises(ValueError):
            validate_shared('robodojo',receipt)
