"""Large upright Panda turns stay inside one Cell move and one control budget."""
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import numpy as np

from simpleharness import so3
from simpleharness.panda import _forward
from simpleharness.panda_planner import PandaPlanner, Reference, _retraction_correction, upright_turn
from simpleharness.planning import JointPlan, PlanRejected
from simpleharness.trajectory import _command, track_turn


class CarryTurnTests(unittest.TestCase):
    def setUp(self):
        self.state = NS(eef_pos=(.01, .035, 1.15), eef_yaw=1.5734, eef_quat=(1., 0., 0., 0.),
                        gripper_opening=.017, joint_pos=(0.,)*6+(-.71,))
        self.target = (.12, -.08, 1.15, 0., -1.5708)
        self.driver = NS(env=NS(raw_obs=lambda: dict(robot0_joint_pos=np.full(7, .1),
                                                      robot0_eef_pos=np.zeros(3),
                                                      robot0_eef_quat=np.array([1., 0., 0., 0.]))))

    def test_half_turn_winds_away_from_stop_and_matches_target(self):
        legs = upright_turn(self.state, self.target)
        self.assertEqual(len(legs), 4)
        travel = np.diff([self.state.eef_yaw]+[leg[4] for leg in legs])
        self.assertTrue(np.all((travel < 0) & (travel >= -.8)))
        np.testing.assert_allclose(legs[-1], (*self.target, 0.))
        self.state.joint_pos = (0.,)*6+(.71,)
        self.assertGreater(upright_turn(self.state, self.target)[0][4], self.state.eef_yaw)

    def test_ordinary_moves_untouched(self):
        self.assertFalse(PandaPlanner(None).split_turns)
        for target in (self.target[:3], (*self.target, 0.), (*self.target[:3], .2, -1.57),
                       (*self.target[:3], 0., 1.0)):
            self.assertFalse(upright_turn(self.state, target))
        self.state.eef_quat = (0., 0., 0., 1.)
        self.assertFalse(upright_turn(self.state, self.target))

    def reference(self, replan=None):
        return Reference(np.zeros((4, 7)), np.zeros((4, 6)), .017, replan=replan)

    def test_retraction_only_for_opted_in_loaded_xyz_from_extension(self):
        payload = NS(obstacles=np.full((2, 3), 3.), spheres=np.array([[0., 0., 0., .04]]),
                     samples=np.zeros((4, 3)), wrist_count=0, support=1.)
        for enabled, target, start, end, active in [
                (True, self.target[:3], -.85, -1.4, True),
                (False, self.target[:3], -.85, -1.4, False),
                (True, self.target, -.85, -1.4, False),
                (True, self.target[:3], -1.4, -.85, False),
                (True, self.target[:3], -1.18, -1.4, True),
                (True, self.target[:3], -1.4, -1.7, False),
                (True, self.target[:3], -.9, -.85, False)]:
            solver = NS(plan=lambda a, b, *_: JointPlan(np.linspace(a, b, 32), .025))
            planner = PandaPlanner(solver, compensate_retraction=enabled)
            planner.ik.base = np.zeros(3), np.eye(3)
            self.state.joint_pos = [-.05, .95, -.1, start, .09, 1.8, 2.22]
            goal = np.array(self.state.joint_pos)
            goal[3] = end
            planner.ik.solve = Mock(return_value=("verified", goal))
            target = (*_forward(goal)[0], *target[3:])
            with patch('simpleharness.panda_planner.estimate_payload', return_value=payload):
                path = planner.plan(self.state, target, 1., 150, [], carrying=True, grasp=object())
                if active:
                    self.assertGreaterEqual(path.steps, 31)
                    with self.assertRaisesRegex(PlanRejected, "available steps"):
                        planner.plan(self.state, target, 1., path.steps-1, [], carrying=True, grasp=object())
            self.assertEqual(path.osc_correction is not None, active)

    def test_retraction_respects_world_axes_and_command_limits_at_settle(self):
        ref = self.reference()
        ref.joints[:] = [-.05, .95, -.1, -.85, .09, 1.8, 2.22]
        rotation = so3.exp([.1, -.3, .4])
        axes = np.kron(np.eye(2), rotation)
        ref.osc_correction = _retraction_correction(ref.joints, rotation)
        base = _retraction_correction(ref.joints, np.eye(3))
        np.testing.assert_allclose(ref.osc_correction, axes @ base @ axes.T, atol=1e-10)
        self.assertGreater(np.linalg.norm(base[0, 3:, :3]), .1)
        for tick in [1, ref.steps+3]:
            u = _command(ref, tick, np.full(6, .2), np.full(6, .6), np.ones(6), np.zeros(6), .3)
            self.assertLessEqual(np.linalg.norm(u[:3]), .300001)
            self.assertLessEqual(np.linalg.norm(u[3:]), .210001)

    def test_replan_uses_measured_arm_and_same_payload(self):
        planner = PandaPlanner(None, split_turns=True)
        payload = NS(obstacles=np.ones((2, 3)), spheres=np.ones((4, 4)))
        planner._solve = Mock(side_effect=lambda *args: self.reference())
        with patch('simpleharness.panda_planner.estimate_payload', return_value=payload) as estimator:
            first = planner.plan(self.state, self.target, 1., 150, [], carrying=True, grasp=object())
            second = first.replan(self.driver.env.raw_obs(), 125)
        self.assertEqual(estimator.call_count, 1)
        self.assertIsNotNone(second.replan)
        args = planner._solve.call_args.args
        np.testing.assert_array_equal(args[0].joint_pos, np.full(7, .1))
        self.assertEqual(args[3], 125)
        self.assertIs(args[6], payload)

    def track(self, ref, budget=20, gaps=(.017,)*3):
        return track_turn(self.driver, self.target[:3], reference=ref, max_steps=budget, gaps=gaps)

    @staticmethod
    def success(*args, **kwargs):
        return (dict(steps_used=4, final_dist_m=.002, final_eef_pos=[.12, -.08, 1.15],
                     terminated=False, truncated=False),
                dict(status=None, orientation_error_rad=.002))

    def test_turn_counts_all_ticks_and_charges_settling(self):
        advance = Mock(return_value=self.reference())
        with patch('simpleharness.trajectory.track', side_effect=self.success) as tracker:
            result, info = self.track(self.reference(advance))
        self.assertEqual(result['steps_used'], 8)
        self.assertEqual([x['start'] for x in info['turn_legs']], [0, 4])
        self.assertEqual(advance.call_args.args[1], 16)
        self.assertEqual(tracker.call_args.kwargs['max_steps'], 16)

    def test_refusal_after_motion_is_not_zero_step_rejection(self):
        advance = Mock(side_effect=PlanRejected('clearance'))
        with patch('simpleharness.trajectory.track', side_effect=self.success) as tracker:
            result, info = self.track(self.reference(advance))
        self.assertEqual((result['steps_used'], info['status'], info['turn_stop']), (4, 'stalled', 'clearance'))
        self.assertEqual(tracker.call_count, 1)

    def test_budget_and_holding_gate_next_leg(self):
        advance = Mock()
        with patch('simpleharness.trajectory.track', side_effect=self.success):
            _, info = self.track(self.reference(advance), budget=4)
            self.assertEqual(info['status'], 'stalled')
            _, info = self.track(self.reference(advance), gaps=[.002]*3)
            self.assertEqual(info['status'], 'grip_changed')
        advance.assert_not_called()

    def test_short_budget_rejects_before_first_dispatch(self):
        planner = PandaPlanner(None, split_turns=True)
        payload = NS(obstacles=np.ones((2, 3)), spheres=np.ones((4, 4)))
        planner._solve = Mock(side_effect=lambda *args: self.reference())
        with patch('simpleharness.panda_planner.estimate_payload', return_value=payload):
            with self.assertRaisesRegex(PlanRejected, 'insufficient steps'):
                planner.plan(self.state, self.target, 1., 25, [], carrying=True, grasp=object())

    def test_second_leg_joint_limit_is_a_stop_on_the_original_clock(self):
        advance = Mock(return_value=self.reference())
        final, info = self.success()
        info.update(status="stalled", joint_stop=dict(tick=4, joint_1based=3))
        with patch('simpleharness.trajectory.track', side_effect=[self.success(), (final, info)]):
            result, info = self.track(self.reference(advance))
        self.assertEqual((result["steps_used"], info["status"], info["joint_stop"]["tick"]),
                         (8, "stalled", 8))
