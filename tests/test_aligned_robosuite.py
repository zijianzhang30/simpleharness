"""Offline regression tests. No model, simulator, GPU, or benchmark steps."""
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import numpy as np

from simpleharness.adapters.robosuite import biforge_full as panda
from simpleharness.manipulation.aligned import Controller
from simpleharness.manipulation.aligned_motion import HexaMotion, joint_observation


ARMS = ('left', 'right')


class World:
    """Echo joint commands. Each test scripts measured gaps independently."""
    arms = ARMS
    step = 0
    over = False

    def __init__(self):
        self.native = NS(horizon=100)
        self.has_gripper = dict.fromkeys(ARMS, True)
        self.command = dict.fromkeys(ARMS, 1.)
        self.gaps = dict.fromkeys(ARMS, .08)
        self.joints = {a:np.array([x, 0., .9, 0., 0., 0., .4]) for a,x in zip(ARMS,(-.2,.2))}
        self.observe = lambda: None

    def control(self, joints, openings):
        self.step += 1
        self.joints = joints
        self.command = openings
        self.observe()
        self.over = self.step >= self.native.horizon

    def proprio(self):
        return self.joints, self.command, self.gaps

    def images(self):
        return {'head':np.zeros((16,16,3), np.uint8)}

    def calibration(self, name):
        return np.eye(3), np.eye(4)


class Chain:
    low = np.full(7, -3.)
    high = np.full(7, 3.)
    rig = NS(table_z=.812, tip_reach=.1)

    def grasp_pose(self, q):
        pose = np.eye(4)
        pose[:3,3] = q[:3]
        return pose

    def frames(self, q):
        return [self.grasp_pose(q)]

    def clip(self, q):
        return np.clip(q, self.low, self.high)


class Motion(HexaMotion):
    def __init__(self):
        self.chains = {a:Chain() for a in ARMS}
        self.speed = NS(joint_cruise=.10)

    def _path(self, arm, q, pose, linear, empty):
        goal = q.copy()
        goal[:3] = pose[0]
        return np.linspace(q,goal,4), None


class PandaFeedback(unittest.TestCase):
    def setUp(self):
        self.world = World()
        self.source = panda.PandaSource(self.world)
        self.ctrl = Controller(self.source, 'robosuite', Motion())

    def act(self, grips=None, wait=0, preview=False):
        return self.ctrl.dispatch('act',[None,grips,False,preview,wait])

    def carry(self, preview=False):
        return self.ctrl.dispatch('carry',[[0.,0.,.93],None,False,preview])

    def test_seven_joints_and_arena_height(self):
        self.assertEqual(self.ctrl.state()['table'], dict(z=.812,method='public_arena_spec'))
        self.assertEqual(self.ctrl.state()['head_source'], 'simulator')
        self.assertEqual(len(self.ctrl.state()['left']['q']), 7)
        with self.assertRaises(ValueError):
            joint_observation(np.zeros(6), count=7)
        with self.assertRaises(ValueError):
            joint_observation(np.zeros(7))
        with self.assertRaisesRegex(ValueError,'Panda motion'):
            Controller(self.source, 'robosuite')

    def test_ik_retries_keep_all_seven_joints(self):
        backend = self.ctrl.motion
        failed = NS(clear=False,reached=False)
        backend.ik = Mock()
        backend.ik.solve.return_value = (failed, [])
        backend.ik.refine.return_value = failed
        q = self.world.joints['left']
        result = HexaMotion._path(backend,'left',q,(q[:3],np.eye(3)),False,False)
        self.assertEqual(result,(None,'ik'))
        seed = backend.ik.refine.call_args.args[-1]
        self.assertEqual(len(seed),7)
        np.testing.assert_allclose(seed[[0,-1]],q[[0,-1]])

    def test_delayed_panda_close_then_carry(self):
        # Lift 100002 measured left gaps at command end and +2, +5, +13.
        # Interpolate between log entries; right side settles slightly later.
        def measure():
            for a,delay in zip(ARMS,(0,2)):
                t = self.world.step - 6 - delay
                self.world.gaps[a] = np.interp(t,[-6,0,2,5,13],[80.,67.44,53.18,29.84,20.86])/1000
        self.world.observe = measure
        grips = dict.fromkeys(ARMS,0.)
        self.assertEqual(self.act(grips,preview=True)['settle_limit'],20)
        self.assertEqual(self.world.step,0)
        row = self.act(grips)
        self.assertTrue(row['ok'])
        self.assertGreater(row['settle_steps'],8)
        self.assertEqual(row['grip'],dict.fromkeys(ARMS,'possible_contact'))
        self.assertFalse(self.ctrl.feedback.lost)
        step = self.world.step
        self.assertEqual(self.carry(True)['steps'],3)
        self.assertEqual(self.world.step,step)
        self.assertTrue(self.carry()['ok'])
        self.assertEqual(self.world.step,step+3)

    def test_timeout_wait_and_repeated_short_waits(self):
        self.source.squeeze_settle_steps = 2
        self.world.observe = lambda: self.world.gaps.update(left=max(.02,.08-.003*self.world.step))
        self.assertEqual(self.act({'left':0.})['stopped'],'grip_unsettled')
        step = self.world.step
        for preview in (True,False):
            with self.assertRaisesRegex(ValueError,'still closing'):
                self.carry(preview)
        self.assertEqual(self.world.step,step)
        self.assertIsNone(self.act(wait=12)['stopped'])
        self.assertEqual(self.act(wait=1)['grip']['left'],'grip_unsettled')
        self.assertEqual(self.act(wait=1)['grip']['left'],'possible_contact')
        self.assertFalse(self.ctrl.feedback.lost)

    def test_empty_grasp_blocks_both_preview_and_motion(self):
        self.world.observe = lambda: self.world.gaps.update(left=.002,right=.003)
        self.act(dict.fromkeys(ARMS,0.))
        t = self.world.step
        for preview in (True,False):
            with self.assertRaisesRegex(ValueError,'left support empty_or_lost, right support empty_or_lost'):
                self.carry(preview)
        self.assertEqual(self.world.step,t)

    def test_slip_on_earlier_hand_while_second_is_closing(self):
        def measure():
            self.world.gaps.update(left=.036 if self.world.step < 9 else .020,
                                   right=.08-.003*self.world.step)
        self.world.observe = measure
        row = self.act(dict.fromkeys(ARMS,0.))
        self.assertEqual(row['stopped'],'left_gap_decreased')
        self.assertEqual(row['grip']['right'],'grip_unsettled')
        self.assertEqual(self.ctrl.feedback.lost,{'left':'gap_decreased'})

    def test_true_slip_persists_until_measured_regrasp(self):
        self.world.observe = lambda: self.world.gaps.update(left=.036,right=.033)
        self.act(dict.fromkeys(ARMS,0.))
        self.world.observe = lambda: self.world.gaps.update(left=.021)
        self.assertEqual(self.act(wait=2)['stopped'],'left_gap_decreased')
        for preview in (True,False):
            with self.assertRaisesRegex(ValueError,'left support gap_decreased'):
                self.carry(preview)
            with self.assertRaisesRegex(ValueError,'Grip loss'):
                self.ctrl.dispatch('release',['right',True,preview])
        self.world.observe = lambda: self.world.gaps.update(left=.079)
        self.act({'left':1.})
        self.world.observe = lambda: self.world.gaps.update(left=.021)
        self.act({'left':0.})
        self.assertFalse(self.ctrl.feedback.lost)
        self.assertTrue(self.carry()['ok'])

    def test_no_extra_grip_steps_on_fixed_wrist_tools(self):
        self.world.has_gripper = dict.fromkeys(ARMS,False)
        self.world.gaps = dict.fromkeys(ARMS,None)
        self.ctrl = Controller(self.source,'robosuite',Motion())
        self.assertEqual(self.act(wait=2)['steps_used'],2)
        self.assertFalse(self.ctrl.unsettled)

    def test_full_adapter_guide_and_capabilities(self):
        with patch.object(panda,'PandaMotion',return_value=Motion()), patch.object(panda,'loop') as loop:
            panda.run(self.world,'offline',None,None,None)
        ctrl, benchmark, _, _, _, _, guide, _, _, caps = loop.call_args.args[:10]
        self.assertEqual(benchmark,'robosuite')
        self.assertIn('20 extra control steps',guide)
        self.assertEqual(ctrl.source.squeeze_settle_steps,20)
        self.assertTrue(caps['grip_measured'])
        self.assertFalse(caps['depth'])

    def test_fixed_tool_grip_command_cannot_succeed_silently(self):
        motion = panda.PandaMotion.__new__(panda.PandaMotion)
        motion.grippers = dict.fromkeys(ARMS, False)
        with self.assertRaisesRegex(ValueError,'fixed tool'):
            motion.plan({}, {}, {'right':0.}, budget=20)

    def test_release_requires_stable_support_in_preview_and_execution(self):
        self.source.squeeze_settle_steps = 1
        self.world.observe = lambda: self.world.gaps.update(left=.02)
        self.act({'left':0.})
        step = self.world.step
        for preview in (True,False):
            with self.assertRaisesRegex(ValueError,'still closing'):
                self.ctrl.dispatch('release',['right',True,preview])
        self.assertEqual(self.world.step,step)
        self.assertEqual(self.act(wait=3)['grip']['left'],'possible_contact')
        self.assertTrue(self.ctrl.dispatch('release',['right',False,False])['ok'])

    def test_native_budget_wins_over_settling(self):
        self.world.native.horizon = 7
        self.ctrl = Controller(panda.PandaSource(self.world), 'robosuite', Motion())
        cmds = dict.fromkeys(ARMS,0.)
        self.assertEqual(self.act(cmds,preview=True)['settle_limit'],1)
        self.assertTrue(self.act(cmds)['ended'])
        self.assertEqual(self.world.step,7)
