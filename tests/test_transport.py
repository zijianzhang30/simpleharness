"""Live Cell transport routing and the lifetime of observed payload surfaces."""
from types import SimpleNamespace as NS
import unittest

import numpy as np

from simpleharness.cells import CellObservations
from simpleharness.geometry import Camera
from simpleharness.panda_planner import Reference
from simpleharness.payload import Payload, check_goal_visibility, fuse_payload
from simpleharness.planning import PlanRejected, check_payload
from simpleharness.rgb import bind_rgb


class TransportTests(unittest.TestCase):
    def setUp(self):
        state = NS(step=0, joint_pos=(0.,)*7, eef_pos=(0., 0., 1.), eef_quat=(1., 0., 0., 0.),
                   eef_pitch=0., eef_yaw=0., gripper_opening=.08, gripper_qpos=(.04, -.04),
                   terminated=False, truncated=False)
        self.closed_gap = .018
        self.fail_plan = False
        self.calls, self.commands, self.log = [], [], []
        progress = NS(adaptive=True, trajectory=True, gaps=[], reference=None,
                      consume=lambda: dict(status="reached"))

        self.progress = progress

        def grip(robot, command, remaining):
            state.step += 1
            state.gripper_opening = self.closed_gap if command == 1 else .08
            return NS(status=None), [state.gripper_opening]*3

        def move_pose(xyz, **kwargs):
            state.step += 1
            state.eef_pos = tuple(xyz)
            progress.gaps.extend([state.gripper_opening]*3)
            self.commands.append(progress.reference)
            return NS(status="reached")

        def plan(current, target, speed, budget, views, *, carrying, grasp, history):
            self.assertTrue(carrying)
            self.assertEqual((len(grasp[1]), len(views)), (2, 2))
            self.calls.append((grasp[0].step, history))
            if self.fail_plan:
                raise PlanRejected("obstructed")
            return Reference(np.zeros((4, 7)), np.zeros((4, 6)), state.gripper_opening,
                             np.array([[0., 0., 0., .04]]), samples=np.zeros((6, 3)))

        self.host = NS(_cell_index=1, _globals={}, robo=NS(state=lambda: state, move_pose=move_pose,
                       image=lambda *a, **kw: np.zeros((2, 2, 3), np.uint8)))
        self.memory = bind_rgb(self.host, record=self.log.append, preflight=lambda *args: "verified",
                               control_steps=lambda: 3*state.step, progress=progress, dual_rgb=True,
                               camera_reader=lambda *a: Camera(np.eye(3), np.eye(4), 2, 2),
                               depth_reader=lambda *a: np.ones((2, 2)), segment_cells=True,
                               gripper_monitor=NS(drive=grip), planner=NS(plan=plan), transport=True)
        self.arm = self.host._globals["robo"]

    def test_route_history_and_release(self):
        a = self.arm
        self.assertTrue(a.move(delta=[0, .04, 0]).ok)
        for anchor in (2, 7):
            self.assertTrue(a.gripper(1).holding)
            self.assertTrue(a.move(delta=[0, 0, .12]).holding)
            self.assertIsNone(self.commands[-1])
            self.assertTrue(a.move(delta=[0, .06, 0]).ok)
            self.assertEqual(self.calls[-1], (anchor, None))
            previous = self.commands[-1]
            self.assertTrue(a.move(delta=[0, 0, .06]).ok)
            self.assertIs(self.calls[-1][1], previous.samples)
            self.assertTrue(a.gripper(-1).ok)
        self.assertTrue(a.move(delta=[.05, 0, 0]).ok)
        self.assertIsNone(self.commands[-1])

    def test_rejection_visible_to_policy_and_retry_keeps_anchor(self):
        a = self.arm
        obs = CellObservations()
        obs.start(a, self.memory, self.log.append)
        a.gripper(1)
        a.move(delta=[0, 0, .12])
        self.fail_plan = True
        t = a.move(delta=[.05, 0, 0])
        self.assertEqual((t.status, t.steps, t.before), ("rejected", 0, t.after))
        self.assertEqual(len(self.commands), 1)
        views = []
        packet = obs.feedback(a, self.memory, self.log.append, views)
        self.assertIn("obstructed", packet['transitions'][-1]['error'])
        self.assertGreaterEqual(len(views), 2)
        with self.assertRaises(RuntimeError):
            a.move(delta=[.02, 0, 0])
        self.host._cell_index += 1
        self.fail_plan = False
        self.assertTrue(a.move(delta=[.02, 0, 0]).ok)
        self.assertEqual(self.calls, [(1, None), (1, None)])

    def test_no_bypass_via_moving_grip_or_second_close(self):
        a = self.arm
        self.assertEqual(a.move(delta=[0, 0, .1], grip=1).status, "rejected")
        self.host._cell_index += 1
        a.gripper(1)
        for delta in ([.01, 0, .12], [0, 0, -.1], [0, 0, .15, .2, 0]):
            self.assertEqual(a.move(delta=delta).status, "rejected")
            self.host._cell_index += 1
        self.assertFalse(self.commands)
        a.move(delta=[0, 0, .1])
        with self.assertRaises(ValueError):
            a.gripper(1)
        self.assertEqual(a.move(delta=[0, 0, .1], grip=-1).status, "rejected")
        self.assertEqual(len(self.commands), 1)

    def test_empty_close_rejects_lift(self):
        self.closed_gap = .002
        self.assertFalse(self.arm.gripper(1).holding)
        self.host._cell_index += 1
        self.assertEqual(self.arm.move(delta=[0, 0, .12]).status, "rejected")
        self.assertFalse(self.commands)

    def test_history_only_enlarges_observed_set(self):
        points = np.random.default_rng(42).uniform(0, .05, (120, 3))
        old = points - .07
        current = Payload(old[:1], points, None, .7, 20)
        self.assertIs(fuse_payload(current, None, .03), current)
        result = fuse_payload(current, old, .03)
        self.assertIs(result.obstacles, current.obstacles)
        for view in (points, old):
            d = np.linalg.norm(view[:, None] - result.spheres[:, :3], axis=2)
            self.assertTrue(np.all((d - result.spheres[:, 3]).min(axis=1) < 0))

    def test_fixed_view_at_carry_goal(self):
        cam = Camera([[100, 0, 50], [0, 100, 50], [0, 0, 1]], np.eye(4), 100, 100)
        local = np.array([[.05, 0., 0.], [-.05, 0., 0.]])
        check_goal_visibility(cam, local, [.41, 0., 1.], np.eye(3))
        for xyz in ([.46, 0., 1.], [0., 0., -1.]):
            with self.assertRaisesRegex(PlanRejected, "fixed image"):
                check_goal_visibility(cam, local, xyz, np.eye(3))

    def test_sweep_reports_world_location_at_obstruction(self):
        poses = np.repeat(np.eye(4)[None], 11, axis=0)
        poses[:, 0, 3] = np.linspace(-.1, .1, 11)
        with self.assertRaisesRegex(PlanRejected, r"world XYZ .*0.04.*sample 5/10"):
            check_payload([[0., .04, 0.]], poses, [[0., 0., 0., .035]])

    def test_joint_stop_identifies_measured_deviation(self):
        from simpleharness.trajectory import track
        q = np.zeros(7)
        raw = dict(robot0_joint_pos=q, robot0_eef_pos=np.zeros(3), robot0_eef_quat=(1., 0., 0., 0.))
        actions = []

        def step(action):
            actions.append(action)
            q[3] = -.105

        driver = NS(env=NS(raw_obs=lambda: raw, terminated=False, truncated=False),
                    _last_obs_gripper=.017, recorded_frame_count=lambda: len(actions), _step_env=step)
        ref = Reference(np.zeros((4, 7)), np.tile([0., 0., 0., np.pi, 0., 0.], (4, 1)),
                        .017, np.array([[0., 0., 0., .04]]))
        _, info = track(driver, [0., 0., 0.], max_steps=5, reference=ref, gripper=1)
        self.assertEqual(info["status"], "stalled")
        self.assertEqual(info["joint_stop"], dict(joint_1based=4, deviation_rad=-.105, limit_rad=.10, tick=1))
        self.assertEqual(len(actions), 1)

    def test_stalled_carry_has_feedback_but_cannot_continue(self):
        a = self.arm
        a.gripper(1)
        a.move(delta=[0, 0, .1])
        stop = dict(joint_1based=5, deviation_rad=.105, limit_rad=.10, tick=3)
        self.progress.consume = lambda: dict(status="stalled", joint_stop=stop)
        self.host.robo.move_pose = self._stalled_driver(self.host.robo.move_pose)
        t = a.move(delta=[.05, 0, 0])
        self.assertEqual(t.status, "stalled")
        self.assertIn("Joint 5", t.error)
        self.host._cell_index += 1
        self.assertEqual(a.move(delta=[.02, 0, 0]).status, "rejected")
        self.assertEqual(len(self.calls), 1)

    @staticmethod
    def _stalled_driver(move):
        def stall(**kwargs):
            move(**kwargs)
            return NS(status="stalled")
        return stall

    def test_absolute_lift_tolerates_small_xy_tracking_residual(self):
        a = self.arm
        self.assertTrue(a.gripper(1).holding)
        for request in (dict(pose=[.004, 0, 1.12]), dict(delta=[.001, 0, .12])):
            self.assertEqual(a.move(**request).status, "rejected")
            self.host._cell_index += 1
        self.assertFalse(self.commands)
        self.assertTrue(a.move(pose=[.0015, -.0006, 1.12]).ok)
        self.assertEqual(self.commands, [None])

    def test_absolute_lift_can_repeat_the_grasp_angles(self):
        a = self.arm
        self.assertTrue(a.gripper(1).holding)
        for request in (dict(pose=[0, 0, 1.12, 0, .021]),
                        dict(delta=[0, 0, .12, .01, 0]),
                        dict(pose=[0, 0, 1.12, 0, 0, 0])):
            self.assertEqual(a.move(**request).status, 'rejected')
            self.host._cell_index += 1
        self.assertFalse(self.commands)
        self.assertTrue(a.move(pose=[.001, .001, 1.12, .007, 2*np.pi-.013]).ok)
        self.assertEqual(self.commands, [None])
        self.assertTrue(a.move(delta=[.05, 0, 0]).ok)
        self.assertEqual(len(self.calls), 1)
