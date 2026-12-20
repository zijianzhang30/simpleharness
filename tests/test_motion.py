"""Controller checks use measured robot state only."""
from math import pi
from types import SimpleNamespace as NS
import unittest

import numpy as np

from simpleharness.libero_rgb import prompt, toolkit_for
from simpleharness.panda import PandaReach, _forward, _task
from simpleharness.progress import ProgressMonitor, WindowProgress, estimate_holding
from simpleharness.rgb import bind_rgb


class MotionTests(unittest.TestCase):
    def test_panda_joint_model_and_reach(self):
        # A LIBERO neutral joint reading. No object or camera measurements.
        q = (0., -.161037389, 0., -2.44459747, 0., 2.2267522, pi/4)
        pos, _, _, _ = _forward(q)
        np.testing.assert_allclose(pos, [.45153534, 0., .26127948], atol=1e-7)
        s = NS(joint_pos=q, eef_pos=(-.20846466, 0., 1.17327948),
               eef_quat=(.9995966, .00024621, -.02840012, -.000006995))
        check = PandaReach()
        self.assertEqual(check(s, (.02, -.11, 1.12, 0., 1.57), .003), "verified")
        self.assertEqual(check(s, (0., 0., 3.), .012), "unreachable")
        s.joint_pos = None
        self.assertEqual(check(s, (0., 0., 1.), .012), "ik_unverified")
        s.joint_pos = q
        s.eef_pos = (.5, 0., 1.)
        self.assertEqual(check(s, (0., 0., 1.), .012), "ik_unverified")

    def test_pose_jacobian(self):
        q = np.array([.2, -.4, .1, -2.3, .3, 2.1, .45])
        target = [.1, -.1, 1.1, .1, -.5]
        base = np.zeros(3), np.eye(3)
        y, jac = _task(q, base, target)
        for i, step in enumerate(np.eye(7) * 1e-7):
            new, _ = _task(q + step, base, target)
            np.testing.assert_allclose((y-new)/1e-7, jac[:, i], atol=1e-6)

    def test_oscillation_and_slow_rotation(self):
        detector = WindowProgress((.012, .05, .05))
        for e in (.03, .04, .03, .04):
            self.assertEqual(detector.sample((e, 0, 0)), "moving")
        self.assertEqual(detector.sample((.03, 0, 0)), "stalled")
        detector = WindowProgress((.012, .05, .05))
        for yaw in (.2, .17, .16, .14, .09, .053):
            self.assertEqual(detector.sample((.03, 0, yaw)), "moving")
        self.assertEqual(detector.sample((.002, 0, .049)), "reached")

    def test_panda_holding_is_uncertain_until_stable(self):
        self.assertTrue(estimate_holding(1, [.025, .0252, .025]))
        self.assertTrue(estimate_holding(1, [.0041, .0041, .0041]))
        self.assertIs(estimate_holding(1, [.002, .0022, .002]), False)
        self.assertIs(estimate_holding(-1, [.08]*3), False)
        for gap in ([], [.02]*2, [.03, .02, .01], [.08]*3, [float("nan")]*3, [-.01]*3):
            self.assertIsNone(estimate_holding(1, gap))
        self.assertIsNone(estimate_holding(-1, [.02]*3))

    def test_grace_for_slow_target_with_late_recovery(self):
        detector = WindowProgress((.012, .05, .05))
        # 5-step samples from a long move past the open upper drawer.
        for mm in (202.56, 183.01, 162.30, 153.60, 152.34, 151.61, 151.08, 150.63,
                   150.24, 149.82, 148.11, 124., 97.82, 71., 42.16, 15.):
            self.assertEqual(detector.sample((mm/1000, 0, 0)), "moving")
        self.assertEqual(detector.sample((.0104, 0, 0)), "reached")
        detector = WindowProgress((.012, .05, .05))
        for i in range(8):
            self.assertEqual(detector.sample((.1 - .0006*i, 0, 0)), "moving")
        self.assertEqual(detector.sample((.0952, 0, 0)), "stalled")

    def test_controller_uses_live_gripper_readings_and_exact_ticks(self):
        class Driver:
            _recording = True
            ticks = 0
            env = NS(raw_obs=lambda: dict(robot0_eef_pos=(0, 0, 0), robot0_eef_quat=(1, 0, 0, 0)))

            def recorded_frame_count(self):
                return self.ticks

            def _step_env(self, action):
                self.ticks += 1
                self._last_obs_gripper = .024

            def move_pose(self, xyz, *, max_steps):
                for _ in range(max_steps):
                    self._step_env(1)
                return {}

        check = ProgressMonitor(Driver, adaptive=True)
        driver = Driver()
        self.assertEqual(driver.move_pose((.03, 0, 0)), {"status": "stalled", "steps_used": 20})
        self.assertEqual([x[0] for x in check.consume()["checks"]], [0, 5, 10, 15, 20])
        self.assertEqual(list(check.gaps), [.024]*3)
        self.assertEqual(driver.move_pose((.03, 0, 0), max_steps=13), {"steps_used": 13})

    def session(self, *, segment=False, diagnose=None, monitor=None, dry_run_moves=False):
        progress = NS(adaptive=True, gaps=[], consume=lambda: dict(status=None, checks=[]))
        s = NS(step=0, joint_pos=None, eef_pos=(0, 0, 1), eef_quat=(1, 0, 0, 0),
               eef_pitch=0, eef_yaw=0, gripper_opening=.08, gripper_qpos=(.04, -.04),
               terminated=False, truncated=False)
        commands = []

        def move(**kwargs):
            commands.append(kwargs)
            if kwargs['xyz'] == list(s.eef_pos):
                return
            s.step += 1
            s.eef_pos = tuple(kwargs['xyz'])
            s.gripper_opening = .02 if kwargs['gripper'] == 1 else .08
            progress.gaps.extend([s.gripper_opening]*3)

        raw = NS(state=lambda: s, image=lambda *a, **k: np.zeros((3, 3, 3), np.uint8),
                 move_pose=move)
        host = NS(_globals={}, _cell_index=1, robo=raw)
        memory = bind_rgb(host, control_steps=lambda: 5*s.step, control_budget=290, segment_cells=segment,
                          diagnose=diagnose, gripper_monitor=monitor, dry_run_moves=dry_run_moves,
                          progress=progress, preflight=lambda s, goal, tol:
                          "verified" if goal[2] < 2 else "unreachable")
        return host._globals['robo'], memory, commands, progress, host

    def test_preview_only_checks_ik_and_does_not_pause_or_change_motion(self):
        robot, memory, commands, progress, host = self.session(segment=True, dry_run_moves=True)
        progress.gaps.extend([.02]*3)
        progress.trajectory = True
        original = robot.state()
        bad = robot.move(pose=[0, 0, 3], dry_run=True)
        self.assertFalse(bad)
        self.assertEqual(bad.status, "unreachable")
        q = robot.move(delta=[.03, 0, 0], dry_run=True)
        self.assertTrue(q.ok)
        self.assertEqual(q.target, (.03, 0., 1.))
        self.assertTrue(robot.move(pose=[0, 0, 1, 0, 0, 0], dry_run=True).ok)
        self.assertEqual((robot.state(), memory.search(), commands, progress.gaps), (original, (), [], [.02]*3))
        with self.assertRaises(KeyError):
            memory.read(frame=0)
        progress.trajectory = False
        live = robot.move(delta=[.03, 0, 0])
        self.assertEqual((live.id, live.before, live.target, live.preflight), (0, 0, q.target, q.status))
        self.assertEqual(len(commands), 1)

    def test_preview_rejects_mixed_actions_and_respects_stop(self):
        robot, memory, commands, _, host = self.session(segment=True, dry_run_moves=True)
        for opt in (dict(grip=1), dict(via=[[0, 0, 1]]), dict(phases=[dict(grip=1)])):
            with self.assertRaises(ValueError):
                robot.move(pose=[0, 0, 1], dry_run=True, **opt)
        with self.assertRaises(TypeError):
            robot.move(delta=[.1, 0, 0], dry_run=0)
        self.assertEqual(commands, [])
        robot.move(pose=[0, 0, 3])
        with self.assertRaisesRegex(RuntimeError, "paused"):
            robot.move(delta=[.1, 0, 0], dry_run=True)
        self.assertEqual(len(memory.search()), 1)
        self.assertEqual(commands, [])

    def test_preview_is_opt_in_and_cannot_clear_a_fault(self):
        disabled, _, commands, _, _ = self.session()
        with self.assertRaises(ValueError):
            disabled.move(pose=[0, 0, 1], dry_run=True)
        self.assertEqual(commands, [])
        robot, memory, commands, _, host = self.session(dry_run_moves=True)

        def interrupted(**kwargs):
            commands.append(kwargs)
            raise RuntimeError("no feedback")

        host.robo.move_pose = interrupted
        with self.assertRaisesRegex(RuntimeError, "no feedback"):
            robot.move(delta=[.01, 0, 0])
        host._cell_index += 1
        for preview in (True, False):
            with self.assertRaisesRegex(RuntimeError, "motion disabled"):
                robot.move(delta=[.01, 0, 0], dry_run=preview)
        self.assertEqual((len(commands), len(memory.search())), (1, 1))

    def test_diagnostic_is_read_only_and_uses_actual_feedback(self):
        from simpleharness.diagnostics import diagnose
        robot, memory, commands, progress, host = self.session(diagnose=diagnose)
        s = host.robo.state()
        s.joint_pos = (0., 0., 0., -1., 0., 1., 2.8873)
        s.eef_yaw = pi-.01
        progress.consume = lambda: dict(status="stalled", tracking=[(5, .01, .02, 5, 0)],
                                        checks=[(i, .03-.002*i, 0., .02) for i in range(6)])
        def partial(**kwargs):
            commands.append(kwargs)
            s.step += 1
            s.eef_pos = (.01, 0., 1.)
        host.robo.move_pose = partial
        t = robot.move(pose=[.03, 0, 1., 0., -pi+.01])
        diag = memory.read().diagnostic
        self.assertEqual((t.steps, len(commands), t.status, t.ok), (5, 1, "stalled", False))
        self.assertEqual(diag.remaining_xyz_m, (.02, 0., 0.))
        self.assertEqual(diag.remaining_pitch_yaw_rad, (0., .02))
        self.assertEqual((diag.nearest_joint_1based, diag.limit_side, diag.margin_rad), (7, "upper", .01))
        self.assertEqual((diag.xyz_gain_m, diag.recent_ticks, diag.slow_channels), (.01, 5, ("translation",)))
        self.assertFalse(diag.possible_slip)

    def test_diagnostic_does_not_confuse_closing_and_slip(self):
        from simpleharness.diagnostics import diagnose
        robot, _, _, _, host = self.session(diagnose=diagnose)
        first = robot.move(delta=[.015, 0, 0], grip=1)
        self.assertFalse(first.diagnostic.possible_slip)
        self.assertIsNone(first.diagnostic.margin_rad)
        s = host.robo.state()
        def narrow(**kw):
            s.step += 1
            s.eef_pos = tuple(kw["xyz"])
            s.gripper_opening -= .006
        host.robo.move_pose = narrow
        self.assertTrue(robot.move(delta=[.01, 0, 0]).diagnostic.possible_slip)
        self.assertFalse(robot.move(delta=[.01, 0, 0], grip=-1).diagnostic.possible_slip)

    def test_gripper_timeout_has_a_nullable_diagnostic(self):
        from simpleharness.diagnostics import diagnose
        def jaw(raw, command, remaining):
            raw.state().step += 1
            raw.state().gripper_opening = .03
            return NS(), [.07, .06, .05, .04, .03]
        robot, memory, _, _, host = self.session(diagnose=diagnose, monitor=NS(drive=jaw))
        t = robot.gripper(+1)
        self.assertEqual(t.status, "settle_timeout")
        self.assertIsNone(t.diagnostic)
        self.assertIsNone(memory.read().diagnostic)
        host._cell_index += 1
        self.assertIsNotNone(robot.move(delta=[.02, 0, 0]).diagnostic)

    def test_tolerance_speed_and_latch(self):
        robot, memory, cmds, _, _ = self.session()
        self.assertEqual(set(vars(robot)), {"state", "observe", "move", "gripper"})
        t = robot.move(delta=[.015, 0, 0], speed=.5, grip=1)
        self.assertEqual((t.tolerance_m, t.control_steps_left, t.holding), (.003, 285, True))
        self.assertEqual((cmds[0]['tol'], cmds[0]['step_clip'], cmds[0]['pitch_step'],
                          cmds[0]['yaw_step']), (.003, .01, .04, .04))
        robot.move(delta=[0, 0, 0], grip=-1)
        self.assertIsNone(memory.read().holding)
        robot.move(delta=[.1, 0, 0])
        self.assertEqual(cmds[-1]['gripper'], 1)
        self.assertEqual(memory.read().tolerance_m, .012)
        self.assertEqual(robot.move(pose=[.12, 0, 1]).tolerance_m, .012)
        self.assertEqual(robot.move(delta=[.005, 0, 0]).tolerance_m, .002)

    def test_segment_chains_only_confirmed_moves(self):
        robot, memory, cmds, _, host = self.session(segment=True)
        for target in ([.01, 0, 1], [.02, 0, 1], [0, 0, 3], [.03, 0, 1]):
            if not robot.move(pose=target).ok:
                break
        self.assertEqual(len(cmds), 2)
        self.assertEqual([t.status for t in memory.search()], ["reached", "reached", "unreachable"])
        with self.assertRaisesRegex(RuntimeError, "paused"):
            robot.move(delta=[.01, 0, 0])
        self.assertEqual(len(cmds), 2)
        host._cell_index += 1
        self.assertTrue(robot.move(delta=[.01, 0, 0]).ok)

    def test_rejection_no_motion_and_stall_guard(self):
        robot, memory, cmds, progress, host = self.session()
        for kwargs in [dict(speed=False), dict(speed=0), dict(speed=1.2), dict(speed=np.nan),
                       dict(speed='fast'), dict(grip=True), dict(grip=0)]:
            with self.assertRaises(ValueError):
                robot.move(delta=[0, 0, .015], **kwargs)
        self.assertEqual(memory.search(), ())
        t = robot.move(pose=[0, 0, 3], grip=1)
        self.assertEqual((t.status, t.steps, t.reached), ("unreachable", 0, False))
        self.assertEqual(cmds, [])
        progress.consume = lambda: dict(status="stalled", checks=[])
        t = robot.move(delta=[.01, 0, 0])
        self.assertEqual(cmds[-1]['gripper'], -1)
        self.assertTrue(t.blocked)
        with self.assertRaisesRegex(RuntimeError, "paused"):
            robot.gripper(1)
        host._cell_index += 1
        robot.move(delta=[0, .03, 0])

    def test_mode_is_opt_in(self):
        with self.assertRaises(ValueError):
            toolkit_for(object, "unused", adaptive_motion=True)
        options = dict(task="drawer", steps=290, turns=40, seconds=900)
        self.assertNotIn("speed=", prompt(**options))
        self.assertIn("speed=", prompt(**options, adaptive_motion=True))
