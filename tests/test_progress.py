from math import cos, nan, pi, sin
from types import SimpleNamespace as NS
import unittest

from simpleharness.progress import ProgressMonitor, StallDetector, _errors


class ProgressTests(unittest.TestCase):
    def test_slow_convergence_near_tolerance(self):
        detector = StallDetector(tolerances=(.012,), gain_caps=(.002,), fraction=.05, patience=4)
        for mm in (17.6, 17.33, 16.53, 15.93, 15.37, 14.84, 14.33, 13.84, 13.39, 12.96, 12.56, 12.17):
            self.assertEqual(detector.sample((mm / 1000,)), "moving")
        self.assertEqual(detector.sample((.01199,)), "reached")

    def test_invalid_measurements_and_config(self):
        config = dict(tolerances=(.01,), gain_caps=(.001,), fraction=.05, patience=2)
        detector = StallDetector(**config)
        for bad in ((nan,), (), (-1,), (.1, .1)):
            with self.assertRaises(ValueError):
                detector.sample(bad)
        for bad in (dict(fraction=0), dict(patience=0), dict(gain_caps=(.01, .01))):
            with self.assertRaises(ValueError):
                StallDetector(**(config | bad))

    def test_rotation_progress_resets_slow_counter(self):
        detector = StallDetector(tolerances=(.012, .05), gain_caps=(.002, .01), fraction=.05, patience=2)
        for angle in (.7, .7, .6, .6):
            self.assertEqual(detector.sample((.005, angle)), "moving")
        self.assertEqual(detector.sample((.005, .6)), "stalled")

    def test_xyzw_and_angle_wrap(self):
        a = (pi - .02) / 2
        raw = dict(robot0_eef_pos=(0, 0, 0), robot0_eef_quat=(cos(a), sin(a), 0, 0))
        pos, pitch, yaw = _errors(raw, (0, 0, 0), 0., -pi + .03)
        self.assertEqual((pos, pitch), (0., 0.))
        self.assertAlmostEqual(yaw, .05)
        raw["robot0_eef_quat"] = (cos(.1), 0, 0, -sin(.1))
        self.assertAlmostEqual(_errors(raw, (0, 0, 0), .2, None)[1], 0.)
        raw["robot0_eef_quat"] = (0, 0, 0, 0)
        with self.assertRaises(RuntimeError):
            _errors(raw, (0, 0, 0), None, None)

    def driver(self, *, ticks=10, advance=0., **flags):
        class Servo:
            _recording = True
            count = 0
            x = 0.

            def __init__(self):
                self.env = NS(raw_obs=lambda: dict(robot0_eef_pos=(self.x, 0, 0),
                                                   robot0_eef_quat=(1, 0, 0, 0)))

            def recorded_frame_count(self):
                return self.count

            def move_pose(self, xyz, *, max_steps):
                self.count += min(ticks, max_steps)
                self.x += advance
                return dict(steps_used=ticks+1, **flags)

        monitor = ProgressMonitor(Servo)
        return Servo(), monitor

    def test_monitor_counts_real_steps_and_consumes_once(self):
        d, monitor = self.driver()
        result = d.move_pose((.08, 0, 0))
        self.assertEqual(result, dict(status="stalled", steps_used=40))
        self.assertEqual([r[0] for r in monitor.consume()["checks"]], [0, 10, 20, 30, 40])
        with self.assertRaises(RuntimeError):
            monitor.consume()
        with self.assertRaises(ValueError):
            ProgressMonitor(type(d))

    def test_hard_limits_and_convergence(self):
        for limit in (11, 150, 200):
            d, monitor = self.driver(advance=.003)
            self.assertEqual(d.move_pose((.09, 0, 0), max_steps=limit)["steps_used"], min(limit, 150))
            self.assertIsNone(monitor.consume()["status"])
        d, monitor = self.driver(advance=.02)
        self.assertEqual(d.move_pose((.05, 0, 0))["steps_used"], 20)
        self.assertIsNone(monitor.consume()["status"])

    def test_no_action_after_stop_or_short_return(self):
        for kw in (dict(terminated=True), dict(truncated=True), dict(error=True),
                   dict(interrupted=True), dict(status="blocked"), dict(ticks=3), dict(ticks=0)):
            d, _ = self.driver(**kw)
            self.assertEqual(d.move_pose((.08, 0, 0))["steps_used"], kw.get("ticks", 10))
        d, _ = self.driver()
        d._recording = False
        with self.assertRaises(RuntimeError):
            d.move_pose((.08, 0, 0))
        self.assertEqual(d.count, 0)


if __name__ == "__main__":
    unittest.main()
