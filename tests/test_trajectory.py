"""Deterministic tests of the H2 tracking loop, with no simulator dependency."""
import math
from types import SimpleNamespace as NS
import unittest

import numpy as np

from simpleharness.libero_rgb import toolkit_for
from simpleharness.progress import ProgressMonitor
from simpleharness.rgb import bind_rgb
from simpleharness.trajectory import (ANGULAR_SPEED, DT, LINEAR_SPEED, Profile,
                                      RAMP, _lagging, _pose, track)


class Driver:
    _recording = True
    _last_obs_gripper = .023

    def __init__(self, frozen=False):
        self.xyz = np.zeros(3)
        self.q = (1., 0., 0., 0.)
        self.frozen = frozen
        self.env = NS(raw_obs=lambda: dict(robot0_eef_pos=self.xyz, robot0_eef_quat=self.q),
                      terminated=False, truncated=False)
        self.log = []

    def recorded_frame_count(self):
        return len(self.log)

    def _step_env(self, action):
        self.log.append(action)
        if not self.frozen:
            self.xyz += .012 * action[:3]

    def move_pose(self, xyz, **kwargs):
        raise AssertionError("native servo must not run alongside the tracker")


class TrajectoryTests(unittest.TestCase):
    def test_trapezoid_and_triangle_share_path_and_respect_rates(self):
        for length, angle, speed in ((.26, .75, 1.), (.01, 0., .7), (.08, -1.2, .3)):
            goal = np.array([.6*length, .8*length, 0., angle, 0.])
            path = Profile(np.zeros(5), goal, speed)
            samples = np.array([path.at(i) for i in range(-1, path.steps+2)])
            np.testing.assert_allclose(samples[-1], goal)
            np.testing.assert_allclose(samples[:, 0] / .6, samples[:, 1] / .8)
            np.testing.assert_allclose(samples[:, 3], angle * samples[:, 0]/goal[0])
            v = np.diff(samples, axis=0)/DT
            for part, cap in ((slice(3), LINEAR_SPEED), (slice(3, 5), ANGULAR_SPEED)):
                rate = np.linalg.norm(v[:, part], axis=1)
                self.assertLessEqual(max(rate), speed*cap + 1e-9)
                self.assertLessEqual(max(abs(np.diff(rate)))/DT, speed*cap/RAMP + 1e-9)
                np.testing.assert_allclose(rate, rate[::-1], atol=1e-10)
                self.assertGreater(max(rate), rate[1]*1.1 if max(rate) else -1.)

    def test_short_arc_and_invalid_pose(self):
        path = Profile(np.array([0., 0., 0., 0., 3.1]), np.array([0., 0., 0., 0., -3.1]), 1.)
        self.assertAlmostEqual(path.delta[4], 2*math.pi-6.2)
        with self.assertRaises(RuntimeError):
            _pose(dict(robot0_eef_pos=(0.,0.,0.), robot0_eef_quat=(0.,0.,0.,0.)))
        d = Driver()
        d.xyz[0] = np.nan
        with self.assertRaises(RuntimeError):
            track(d, [0.,0.,0.], max_steps=15)
        self.assertFalse(d.log)

    def test_convergence_ledger_and_grip(self):
        class Sim(Driver):
            pass
        p = ProgressMonitor(Sim, adaptive=True, trajectory=True)
        d = Sim()
        r = d.move_pose([.14, .08, 0.], gripper=1)
        info = p.consume()
        self.assertEqual(len(d.log), r['steps_used'])
        self.assertLessEqual(r['final_dist_m'], .012)
        self.assertIsNone(info['status'])
        self.assertEqual(len(info['checks']), len(d.log)+1)
        self.assertEqual(len(info['tracking']), len(d.log))
        self.assertTrue(all(a.shape==(7,) and max(abs(a))<=1 and a[-1]==1 for a in d.log))
        self.assertEqual(list(p.gaps), [.023]*3)
        np.testing.assert_allclose(d.xyz[0]*.08, d.xyz[1]*.14, atol=1e-8)
        with self.assertRaises(RuntimeError):
            p.consume()

    def test_frozen_and_slow_boundary(self):
        d = Driver(True)
        r, info = track(d, [.21, 0., 0.], max_steps=150)
        self.assertEqual(info['status'], 'stalled')
        self.assertLess(r['steps_used'], 20)
        self.assertEqual(info['tracking'][-1][3], 5)
        # Slow progress near the actual tolerance counts, but a frozen hand does not.
        lag = np.array([.01205, 0., 0., 0., 0.])
        self.assertFalse(_lagging(lag, np.zeros(5), lag*.004, (.012,.05))[0])
        self.assertTrue(_lagging(lag, np.zeros(5), np.zeros(5), (.012,.05))[0])

    def test_terminal_and_step_limit(self):
        d = Driver()
        r, _ = track(d, [0.,0.,0.], max_steps=10)
        self.assertEqual(r['steps_used'], 0)
        r, info = track(d, [.25,0.,0.], max_steps=3)
        self.assertEqual((r['steps_used'], len(info['checks'])), (3,4))
        for flag in ('terminated', 'truncated'):
            class Stop(Driver):
                def _step_env(self, action):
                    super()._step_env(action)
                    setattr(self.env, flag, True)
            driver = Stop()
            r, _ = track(driver, [.08,0.,0.], max_steps=10)
            self.assertTrue(r[flag])
            self.assertEqual(len(driver.log), 1)
            track(driver, [.08,0.,0.], max_steps=10)
            self.assertEqual(len(driver.log), 1)

    def test_missing_tick_and_bad_settings(self):
        d = Driver()
        d._step_env = lambda a: None
        with self.assertRaisesRegex(RuntimeError, 'missing'):
            track(d, [0.,.1,0.], max_steps=10)
        with self.assertRaises(ValueError):
            toolkit_for(object, 'unused', trajectory_motion=True)
        with self.assertRaises(ValueError):
            track(d, [.1,0.,0.], max_steps=0)
        with self.assertRaises(ValueError):
            track(d, [.1,0.,0.], max_steps=5, target_pitch=float('nan'))

    def test_runtime_budget_and_single_transition(self):
        class Mock(Driver):
            pass
        p = ProgressMonitor(Mock, adaptive=True, trajectory=True)
        d = Mock()
        def state():
            return NS(step=len(d.log), joint_pos=None, eef_pos=d.xyz, eef_quat=d.q,
                      eef_pitch=0., eef_yaw=0., gripper_opening=.023,
                      gripper_qpos=(.011,-.012), terminated=False, truncated=False)
        raw = NS(state=state, move_pose=d.move_pose, image=lambda *a, **k: np.zeros((3,3,3),np.uint8))
        h = NS(_globals={}, _cell_index=1, robo=raw)
        memory = bind_rgb(h, control_steps=d.recorded_frame_count, control_budget=4,
                          progress=p, preflight=lambda *args: 'verified')
        api = h._globals['robo']
        self.assertEqual(set(vars(api)), {'observe','state','move','gripper'})
        t = api.move(delta=[.13,0.,0.], speed=.5, grip=1)
        self.assertEqual((len(memory.search()), t.steps, t.control_steps_left), (1,4,0))
        self.assertTrue(all(a[-1]==1 for a in d.log))
        t = api.move(delta=[.15,0.,0.], grip=-1)
        self.assertEqual((t.status,t.steps,len(d.log)), ('no_steps',0,4))

    def test_pitch_only_and_frozen_translation(self):
        class Turn(Driver):
            angle = 0.

            def _step_env(self, action):
                super()._step_env(action)
                self.angle += .12 * action[3]
                self.q = (math.cos(self.angle/2), 0., 0., -math.sin(self.angle/2))

        d = Turn(True)
        result, info = track(d, [0., 0., 0.], max_steps=150, target_pitch=-1.4)
        self.assertIsNone(info['status'])
        self.assertAlmostEqual(result['final_pitch'], -1.4, delta=.05)
        self.assertTrue(all(a[4] == a[5] == 0 for a in d.log))
        d = Turn(True)
        result, info = track(d, [.2, 0., 0.], max_steps=150, target_pitch=-1.4)
        self.assertEqual(info['status'], 'stalled')
        self.assertLess(result['steps_used'], info['planned_steps'])
        self.assertLess(result['final_pitch'], 0.)

    def test_stall_pauses_cell_and_preserves_motion_feedback(self):
        class Frozen(Driver):
            pass
        progress = ProgressMonitor(Frozen, adaptive=True, trajectory=True)
        d = Frozen(True)
        def state():
            return NS(step=len(d.log), joint_pos=None, eef_pos=d.xyz, eef_quat=d.q,
                      eef_pitch=0., eef_yaw=0., gripper_opening=.023,
                      gripper_qpos=(.011,-.012), terminated=False, truncated=False)
        raw = NS(state=state, move_pose=d.move_pose, image=lambda *a, **k: np.zeros((3,3,3),np.uint8))
        h = NS(_globals={}, _cell_index=1, robo=raw)
        log = []
        bind_rgb(h, control_steps=d.recorded_frame_count, control_budget=90,
                 record=log.append, progress=progress, preflight=lambda *args: 'verified')
        api = h._globals['robo']
        t = api.move(delta=[.14, 0., 0.], grip=1)
        self.assertTrue(t.blocked)
        self.assertEqual(t.status, 'stalled')
        self.assertEqual(t.control_steps_left, 90-len(d.log))
        self.assertEqual(len(next(e['tracking'] for e in log if e['event']=='progress')),len(d.log))
        with self.assertRaisesRegex(RuntimeError, 'paused'):
            api.move(delta=[.02, 0., 0.])
        h._cell_index += 1
        d.frozen = False
        self.assertTrue(api.move(delta=[.06, 0., 0.]).reached)
        self.assertTrue(all(a[-1] == 1 for a in d.log))
