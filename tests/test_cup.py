import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np

from simpleharness import so3
from simpleharness.cup import lifted_cup_scene
from simpleharness.panda import _HAND
from simpleharness.rgb import bind_rgb
from simpleharness.geometry import Camera
from simpleharness.panda_planner import PandaPlanner, Reference, hand_spheres
from simpleharness.planning import AspireCuRobo, JointPlan, PlanRejected
from simpleharness.trajectory import track


class CupTests(unittest.TestCase):
    def setUp(self):
        self.state = NS(eef_pos=(.2, .1, 1.1), eef_quat=(1., 0., 0., 0.),
                        joint_pos=(0, -.16, 0, -2.44, 0, 2.22, .78), gripper_opening=.017)
        angle, height = np.mgrid[0:2*np.pi:65j, -.03:.08:28j].reshape(2, -1)
        self.cup = np.column_stack((-.06+.045*np.cos(angle), .045*np.sin(angle), height))
        self.world = lambda local: self.state.eef_pos + local @ so3.measured(self.state.eef_quat).T

    def test_fit_and_keep_nearby_obstacle_outside_cylinder(self):
        obstacle = self.world(np.array([[-.06, .052, .025]]))
        with patch('simpleharness.cup.cloud', return_value=np.vstack((self.world(self.cup), obstacle))):
            points, spheres = lifted_cup_scene(self.state, [(None, None)])
        np.testing.assert_allclose(points, obstacle)
        np.testing.assert_allclose(spheres[:3, 0], -.06)
        distances = np.linalg.norm(self.cup[:, None]-spheres[:, :3], axis=2)
        self.assertTrue(np.all(np.min(distances-spheres[:, 3], axis=1) <= 0))

    def test_missing_depth_no_background_or_grasp_rejected(self):
        for local in [self.cup[:25], self.cup, self.cup * [1, .4, 1]]:
            with patch('simpleharness.cup.cloud', return_value=self.world(local)):
                with self.assertRaises(PlanRejected):
                    lifted_cup_scene(self.state, [(None, None)])
        for gap in (.001, .08, np.nan):
            self.state.gripper_opening = gap
            with self.assertRaises(PlanRejected):
                lifted_cup_scene(self.state, [(None, None)])

    def test_attachment_transform_roundtrip(self):
        local = np.array([[-.061, .005, .03, .049]])
        mounted = hand_spheres(local)
        hand = _HAND.T @ so3.exp((0, 0, -np.pi/4))
        np.testing.assert_allclose(hand @ mounted[0, :3] + [0, 0, .107-.2035], local[0, :3])
        self.assertAlmostEqual(mounted[0, 3], .064)

    def test_failed_gpu_plan_detaches(self):
        calls = []
        params = NS(link_spheres=NS(new_tensor=np.asarray), get_link_spheres=lambda name: range(4))
        manager = NS(kinematics_params=params, update=lambda *args: calls.append('mounted'),
                     detach=calls.append)
        planner = NS(trajopt_solver=NS(core=NS(attachment_manager=manager)))
        service = NS(_robot_config=lambda _: 'franka.yml', _validate=lambda _: None,
                     _planner=lambda _: planner, _state=lambda *_: None, _joint_goal=lambda *_: None,
                     _configuration_feasibility=lambda *_: (True, False))
        for feasibility, message in [((True, False), 'goal infeasible. Start verified'),
                                     ((False, True), 'start infeasible. Changing the goal'),
                                     ((False, False), 'start and goal infeasible'),
                                     (None, 'feasibility unavailable'),
                                     ((True,), 'feasibility unavailable')]:
            calls.clear()
            service._configuration_feasibility = lambda *_: feasibility
            with self.subTest(feasibility=feasibility), self.assertRaisesRegex(PlanRejected, message):
                AspireCuRobo._carry(service, None, [[0, 0, .1, .05]])
            self.assertEqual(calls, ['mounted', 'attached_object'])

    def test_payload_path_rechecked_before_dispatch(self):
        def plan(start, goal, points, attachment):
            self.assertAlmostEqual(attachment[0, 3], .055)
            return JointPlan(np.linspace(start, goal, 10), .025)
        planner = PandaPlanner(NS(plan=plan))
        spheres = np.array([[-.06, 0., 0., .04]])
        target = np.add(self.state.eef_pos, [.08, 0., 0.])
        for xyz, blocked in [([.5, 0., 0.], False), ([-.02, 0., 0.], True)]:
            scene = self.world(np.array([xyz]))
            with patch('simpleharness.panda_planner.lifted_cup_scene', return_value=(scene, spheres)):
                if blocked:
                    with self.assertRaisesRegex(PlanRejected, 'clearance'):
                        planner.plan(self.state, target, 1., 150, [], carrying=True)
                else:
                    ref = planner.plan(self.state, target, 1., 150, [], carrying=True)
                    self.assertEqual(ref.grasp_gap, .017)

    def test_tracker_stops_on_slip(self):
        raw = dict(robot0_joint_pos=np.zeros(7), robot0_eef_pos=np.zeros(3),
                   robot0_eef_quat=self.state.eef_quat)
        log = []
        def step(action):
            log.append(action)
            driver._last_obs_gripper = .002
        driver = NS(env=NS(raw_obs=lambda: raw, terminated=False, truncated=False),
                    _last_obs_gripper=.017, recorded_frame_count=lambda: len(log), _step_env=step)
        ref = Reference(np.zeros((4, 7)), np.tile([0., 0., 0., np.pi, 0., 0.], (4, 1)),
                        .017, np.array([[0., 0., 0., .04]]))
        _, info = track(driver, [0., 0., 0.], max_steps=5, reference=ref, gripper=1)
        self.assertEqual((info['status'], len(log)), ('grip_changed', 1))
        self.assertEqual(log[0][-1], 1)

    def test_host_requires_grasp_and_allows_retry_after_zero_steps(self):
        state = self.state
        state.step = 0
        state.eef_pitch = state.eef_yaw = 0.
        state.gripper_qpos = (.0085, -.0085)
        state.terminated = state.truncated = False
        calls = []

        def refuse(*args, **kwargs):
            calls.append(kwargs)
            raise PlanRejected("blocked")

        def grip(robot, command, remaining):
            state.step += 1
            state.gripper_opening = .017 if command == 1 else .08
            return NS(status=None), [state.gripper_opening]*3

        host = NS(_cell_index=0, _globals={}, robo=NS(state=lambda: state,
                  image=lambda *a, **kw: np.zeros((2, 2, 3), np.uint8),
                  move_pose=lambda **kw: self.fail("unexpected command")))
        bind_rgb(host, preflight=lambda *args: "verified", control_steps=lambda: 3*state.step,
                 progress=NS(adaptive=True, trajectory=True, gaps=[]), dual_rgb=True,
                 camera_reader=lambda *a: Camera(np.eye(3), np.eye(4), 2, 2),
                 depth_reader=lambda *a: np.ones((2, 2)), segment_cells=True,
                 gripper_monitor=NS(drive=grip), initial_gripper=1)
        host._install_motion_planner(NS(plan=refuse), lifted_cup=True)
        arm = host._globals["robo"]
        self.assertEqual(arm.move(delta=[.04, 0, 0]).status, "rejected")
        self.assertFalse(calls)
        host._cell_index += 1
        self.assertTrue(arm.gripper(1).holding)
        for _ in range(2):
            t = arm.move(delta=[.04, 0, 0])
            self.assertEqual((t.status, t.steps), ("rejected", 0))
            host._cell_index += 1
        self.assertTrue(arm.gripper(-1).ok)
        self.assertEqual(arm.move(delta=[.04, 0, 0]).status, "rejected")
        self.assertEqual(calls, [{"carrying": True}, {"carrying": True}, {}])
