"""Scripted public joint feedback, including the native X5 gripper adapter."""
import unittest

import numpy as np

from simpleharness.aligned import Controller
from simpleharness.dojo_grip import GripController, GripSession
from test_aligned import Source, Stub
from test_dojo_grip import Native


LEFT = {'left': ([-.2,0,.85], None)}
BOTH = dict(LEFT, right=([.2,0,.85], None))


class Settling(unittest.TestCase):
    def setUp(self):
        self.src = Source()
        self.ctrl = Controller(self.src,'robotwin',Stub())

    def move(self, poses=LEFT, preview=False):
        return self.ctrl.dispatch('route',[poses,False,False,preview])

    def delay(self, **lags):
        def hook():
            if self.src.step >= 3:
                for arm, values in lags.items():
                    self.src.joints[arm][2] -= values[self.src.step-3]
        self.src.hook = hook

    def test_preview_and_ideal_tracking(self):
        preview = self.move(preview=True)
        self.assertEqual((preview['steps'],preview['settle_limit'],self.src.step),(3,8,0))
        row = self.move()
        self.assertTrue(row['ok'])
        self.assertEqual((row['steps_used'],row['settle_steps'],row['settle_reason']),(3,0,'converged'))

    def test_dual_waits_for_slower_arm(self):
        self.delay(left=[.03,.017,.004],right=[.015,.002,0])
        row = self.move(BOTH)
        self.assertTrue(row['ok'])
        self.assertEqual((row['steps_used'],row['settle_steps'],row['settle_reason']),(5,2,'converged'))
        self.assertEqual(row['state']['remaining'],15)
        self.assertAlmostEqual(row['pre_settle_error_m']['left'],.03)
        self.assertAlmostEqual(row['peak_joint_error_rad'],.03)
        self.assertAlmostEqual(row['final_joint_error_rad'],.004)
        self.assertAlmostEqual(row['error_m']['left'],.004)

    def test_stalled_arm_stops_both(self):
        self.delay(left=[.03,.0298,.0297],right=[.03,.025,.02])
        row = self.move(BOTH)
        self.assertFalse(row['ok'])
        self.assertEqual((row['settle_steps'],row['settle_reason'],row['stopped']),(2,'stalled','tcp_error'))

    def test_skip_only_small_joint_lag_with_precise_pose(self):
        for joint,deg,steps in ((.02,.5,0),(.02,2.,2),(.08,.5,2)):
            with self.subTest(joint=joint,deg=deg):
                src = Source()
                backend = Stub()
                fk = backend.grasp_pose
                def rotated(q):
                    pose = fk(q)
                    if q[4]:
                        c,s = np.cos(np.radians(deg)),np.sin(np.radians(deg))
                        pose[:2,:2] = [[c,-s],[s,c]]
                    return pose
                backend.grasp_pose = rotated
                src.hook = lambda: src.joints['left'].__setitem__(4,joint)
                row = Controller(src,'robodojo',backend).dispatch('route',[LEFT,False,False,False])
                self.assertEqual(row['settle_steps'],steps)
                self.assertEqual(row['settle_reason'],'stalled' if steps else 'pose_close')

    def test_slow_joint_cap_and_terminal_budget(self):
        self.delay(left=np.linspace(.05,.02,9))
        row = self.move()
        self.assertEqual((row['steps_used'],row['settle_steps'],row['settle_reason']),(11,8,'limit'))
        self.assertEqual(row['stopped'],'tcp_error')
        self.src.env.step_lim = 15
        self.assertEqual(self.move(preview=True)['settle_limit'],1)
        self.src.hook = lambda: self.src.joints['left'].__setitem__(2,.8)
        row = self.move()
        self.assertTrue(row['ended'])
        self.assertEqual((row['steps_used'],row['settle_steps'],self.src.step),(4,1,15))

    def test_idle_arm_grip_and_wait_do_not_extend(self):
        self.src.hook = lambda: self.src.joints['right'].__setitem__(4,.05)
        self.assertEqual(self.move()['steps_used'],3)
        for grips,wait in (({'left':1.},0),(None,4)):
            row = self.ctrl.dispatch('act',[None,grips,False,False,wait])
            self.assertEqual((row['steps_used'],row['settle_steps']),(wait or 3,0))

    def test_tracking_guard_spans_final_waypoint(self):
        self.delay(left=[.4,.4])
        row = self.move()
        self.assertEqual((row['stopped'],row['settle_steps']),('joint_tracking_error',1))

    def test_carry_drift_during_hold(self):
        self.delay(left=[.03,.025],right=[.03,0])
        row = self.ctrl.dispatch('carry',[[0,0,.85],None,False,False])
        self.assertEqual((row['stopped'],row['settle_steps']),('relative_pose_drift',1))

    def test_turn_axis_guard_during_hold(self):
        self.delay(left=[.03,.02])
        hook = self.src.hook
        def drift():
            hook()
            if self.src.step == 4:
                self.src.joints['left'][0] += .01
        self.src.hook = drift
        plan = self.ctrl.motion.plan(self.ctrl.arms,LEFT,{},20)
        row = self.ctrl.execute(plan,False,required=['left'],
                                axis_guard=('left',np.array([-.2,0,.8]),[0,0,1],.004))
        self.assertEqual((row['stopped'],row['settle_steps']),('turn_axis_drift',1))

    def test_dojo_slip_during_hold_preserves_targets_and_latches(self):
        class Delayed(Native):
            def take_action(self, action):
                if len(self.actions) == 6:
                    self.applied['left'] = .17
                super().take_action(action)
                if len(self.actions) >= 6:
                    for arm in BOTH:
                        key = arm+'_arm_joint_state'
                        q = list(self.state[key])
                        q[2] -= .03
                        self.state[key] = q

        env = Delayed()
        ctrl = GripController(GripSession(env,{}),Stub())
        ctrl.dispatch('act',[None,{'left':0.,'right':0.},False,False,0])
        row = ctrl.dispatch('carry',[[0,0,.85],None,True,False])
        self.assertEqual((row['stopped'],row['settle_reason']),('left_suspected_slip','interrupted'))
        self.assertEqual(row['settle_steps'],1)
        self.assertEqual(env.actions[-1],env.actions[-2])
        self.assertEqual(env.actions[-1]['right_ee_joint_state'],[0.])
        with self.assertRaisesRegex(ValueError,'next turn'):
            ctrl.dispatch('act',[None,{'right':1.},False,False,0])
        self.assertEqual(len(env.actions),7)


class MeasuredClosure(unittest.TestCase):
    def start(self, opened=('left','right'), limit=25):
        self.src = Source(limit=limit)
        for a in opened:
            self.src.gaps[a] = .09
            self.src.commands[a] = 1.
        self.ctrl = Controller(self.src,'robotwin',Stub())

    def squeeze(self, arms=('left','right'), preview=False, poses=None):
        return self.ctrl.dispatch('act',[poses,dict.fromkeys(arms,0.),False,preview,0])

    def test_delayed_dual_close_then_reopen_only_empty_hand(self):
        self.start()
        # Reproduce the delayed closure from the two-bottle trace. Intermediate
        # gaps between the logged observations are synthetic.
        gaps = [(.06631,.05410),(.04229,.04182),(.020,.038),(0.,.03761)]
        def hook():
            left,right = gaps[min(3,max(0,self.src.step-3))]
            self.src.gaps.update(left=left,right=right)
        self.src.hook = hook
        self.assertEqual(self.squeeze(preview=True)['settle_limit'],8)
        self.assertEqual(self.src.step,0)
        row = self.squeeze()
        self.assertEqual((row['steps_used'],row['settle_steps']),(8,5))
        self.assertEqual(row['grip'],dict(left='empty_or_lost',right='possible_contact'))
        self.assertEqual(self.ctrl.feedback.lost,{})
        with self.assertRaisesRegex(ValueError,'left support'):
            self.ctrl.dispatch('release',['right',True,False])
        self.src.hook = lambda:self.src.gaps.update(left=.09)
        self.ctrl.dispatch('act',[None,{'left':1.},False,False,0])
        self.assertEqual(self.src.commands,dict(left=1.,right=0.))
        self.src.hook = lambda:self.src.gaps.update(left=.04)
        self.assertEqual(self.squeeze(('left',))['grip']['left'],'possible_contact')
        self.assertTrue(self.ctrl.dispatch('carry',[[0.,0.,.9],None,False,False])['ok'])

    def test_detect_slip_on_loaded_arm_while_other_closes(self):
        self.start(('left',))
        def hook():
            if self.src.step == 4:
                self.src.gaps['right'] = .01
        self.src.hook = hook
        row = self.squeeze(('left',))
        self.assertEqual((row['stopped'],row['settle_steps']),('right_gap_decreased',1))
        with self.assertRaisesRegex(ValueError,'Grip loss'):
            self.ctrl.dispatch('act',[None,{'left':1.},False,False,0])
        self.assertEqual(self.src.step,4)

    def test_does_not_relax_loss_on_existing_grasp(self):
        self.start(())
        self.src.hook = lambda:self.src.gaps.update(left=.002)
        row = self.squeeze()
        self.assertEqual((row['stopped'],row['steps_used']),('left_empty_or_lost',1))

    def test_close_and_pose_share_one_allowance(self):
        self.start()
        self.src.hook = lambda:self.src.gaps.update(left=.09-.003*self.src.step)
        row = self.squeeze(poses=BOTH)
        self.assertEqual((row['settle_steps'],row['settle_reason']),(8,'limit'))
        self.assertFalse(row['ok'])
        self.assertEqual(row['stopped'],'grip_unsettled')
        self.assertEqual(row['state']['grip']['left'],'grip_unsettled')
        self.assertEqual(row['grip']['right'],'possible_contact')
        with self.assertRaisesRegex(ValueError,'still closing'):
            self.ctrl.dispatch('carry',[[0.,0.,.9],None,True,False])
        self.assertEqual(self.src.step,11)
        self.src.hook = lambda:None
        self.ctrl.dispatch('act',[None,None,False,False,3])
        self.assertTrue(self.ctrl.dispatch('carry',[[0.,0.,.9],None,False,False])['ok'])

    def test_terminal_step_is_never_exceeded(self):
        self.start(limit=4)
        self.assertEqual(self.squeeze(preview=True)['settle_limit'],1)
        self.assertTrue(self.squeeze()['ended'])
        self.assertEqual(self.src.step,4)
