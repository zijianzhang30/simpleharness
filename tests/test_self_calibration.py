import json
from dataclasses import replace
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from simpleharness.geometry import Camera
from simpleharness.rgb import Observation, RobotState
from simpleharness.self_calibration import Landmark, calibrate, gripper_landmark, on_plane
from tools.calibrate_rgb import calibrate_libero, sample_libero


def camera(dx=0):
    pitch = .37
    c, s = np.cos(pitch), np.sin(pitch)
    return Camera([[304, 0, 160], [0, 304, 120], [0, 0, 1]],
                  [[1, 0, 0, dx], [0, -c, -s, .35], [0, s, -c, 1], [0, 0, 0, 1]], 320, 240)


def sample(c):
    positions = np.random.default_rng(6).uniform(-.15, .15, size=(18, 3))
    positions = np.vstack([positions, np.eye(3)*.12, -np.eye(3)*.12])
    points = [Landmark(tuple(p), c.project(p)[:2], (240, 320)) for p in positions]
    return points[:18], points[18:]


class CalibrationTest(unittest.TestCase):
    def test_unknown_camera_and_known_plane(self):
        train, check = sample(camera())
        result = calibrate(train, check)
        self.assertFalse(result.reused)
        self.assertLess(max(result.check_errors_px), 1e-6)
        np.testing.assert_allclose(result.camera.intrinsics, camera().intrinsics, atol=1e-6)
        np.testing.assert_allclose(result.camera.camera_to_world, camera().camera_to_world, atol=1e-6)
        for p in check:
            np.testing.assert_allclose(on_plane(result.camera, p.pixel_rc, p.xyz[2]), p.xyz, atol=1e-7)

    def test_reject_plane_and_stale_checks(self):
        train, check = sample(camera())
        flat = [replace(p, xyz=(*p.xyz[:2], 0)) for p in train]
        with self.assertRaisesRegex(ValueError, "coverage"):
            calibrate(flat, check)
        with self.assertRaisesRegex(ValueError, "overlap"):
            calibrate(train, train[:6])
        with self.assertRaisesRegex(ValueError, "reprojection"):
            calibrate(train, sample(camera(.04))[1])
        with self.assertRaisesRegex(ValueError, "size"):
            calibrate(train, [replace(p, size_hw=(320, 320)) for p in check])
        with self.assertRaises(ValueError):
            calibrate(train, check[:3])
        with self.assertRaises(ValueError):
            calibrate(train, [replace(check[0], pixel_rc=(np.nan, 5)), *check[1:]])

    def test_cache_rechecked_before_use(self):
        def unexpected_training():
            self.fail("training should not run")
            yield
        train, check = sample(camera())
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'camera.json'
            kw = dict(cache=path, rig='table-A')
            self.assertFalse(calibrate(train, check, **kw).reused)
            self.assertTrue(calibrate(unexpected_training(), check, **kw).reused)
            moved, fresh = sample(camera(.04))
            before = path.read_bytes()
            with self.assertRaises(ValueError):
                calibrate([], fresh, **kw)
            self.assertEqual(path.read_bytes(), before)
            updated = calibrate(moved, fresh, **kw)
            self.assertFalse(updated.reused)
            self.assertAlmostEqual(updated.camera.camera_to_world[0, 3], .04)
            self.assertFalse(calibrate(moved, fresh, cache=path, rig="table-B").reused)
            path.write_text("{")
            self.assertFalse(calibrate(train, check, **kw).reused)
            self.assertIn("pose", json.loads(path.read_bytes()))

    def test_simulator_startup_routes(self):
        train, checks = sample(camera())
        calls = []

        def take(robot, p):
            calls.append(p)
            return p, None

        with tempfile.TemporaryDirectory() as folder, patch(
            "tools.calibrate_rgb.sample_libero", side_effect=take
        ), patch("tools.calibrate_rgb.gripper_landmark", side_effect=lambda a, b: a):
            kw = dict(cache=Path(folder) / "camera.json", rig="table")
            first = calibrate_libero(None, train, checks, **kw)
            self.assertFalse(first.reused)
            self.assertEqual(calls, train + checks)
            calls.clear()
            repeat = calibrate_libero(None, train, checks, **kw)
            self.assertTrue(repeat.reused)
            self.assertEqual(calls, checks)
            calls.clear()
            moved, fresh = sample(camera(.04))
            self.assertFalse(calibrate_libero(None, moved, fresh, **kw).reused)
            self.assertEqual(calls, fresh + moved)

    def test_invalid_ray(self):
        for rc, height in [((120, 160), 2), ((120, -1), 0), ((20, 20), np.nan)]:
            with self.assertRaises(ValueError):
                on_plane(camera(), rc, height)
        side = Camera(np.eye(3), [[0, 0, 1, 0], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1]], 2, 2)
        with self.assertRaisesRegex(ValueError, "parallel"):
            on_plane(side, (0, 0), 0)


class LandmarkTest(unittest.TestCase):
    def setUp(self):
        s = RobotState(1, (.2, .1, .7), (1, 0, 0, 0), 0, 0, None, (), .08, False, False)
        a = np.zeros((256, 256, 3), np.uint8)
        b = a.copy()
        a[96:104, 90:98] = a[96:104, 122:130] = 255
        b[96:104, 104:116] = 255
        b[12, 13] = 255
        self.a = Observation(1, "agentview", 0, s, a)
        self.b = Observation(2, "agentview", 1, replace(s, step=2, gripper_opening=.002), b)

    def test_differencing(self):
        p = gripper_landmark(self.a, self.b)
        np.testing.assert_allclose(p.pixel_rc, (100, 110), atol=.5)
        np.testing.assert_allclose(p.xyz, self.a.state.eef_pos)

    def test_reject_unreliable_pairs(self):
        for change in [dict(step=1), dict(gripper_opening=.03), dict(eef_pos=(.21, .1, .7)),
                       dict(eef_quat=(.8, .6, 0, 0)), dict(terminated=True)]:
            with self.assertRaises(ValueError):
                gripper_landmark(self.a, replace(self.b, state=replace(self.b.state, **change)))
        for change in [dict(camera="wrist"), dict(rgb=self.a.rgb), dict(rgb=255-self.a.rgb)]:
            with self.assertRaises(ValueError):
                gripper_landmark(self.a, replace(self.b, **change))

    def test_collector_stops_on_stall_or_unexpected_contact(self):
        calls = []
        common = dict(terminated=False, truncated=False, error=None, blocked=False, after=1,
                      control_steps_left=50)
        move = SimpleNamespace(**common, status="stalled", reached=False)

        def grip(command):
            calls.append(command)
            return SimpleNamespace(**common, status="commanded", settled=True,
                                   opening_m=.08 if command == -1 else .02)

        robo = SimpleNamespace(state=lambda: self.a.state, move=lambda **kw: move, gripper=grip,
                               observe=lambda camera: self.a)
        with self.assertRaisesRegex(RuntimeError, "stalled"):
            sample_libero(robo, [0, 0, 0])
        self.assertEqual(calls, [])
        move.reached, move.status = True, "reached"
        with self.assertRaisesRegex(RuntimeError, "contact"):
            sample_libero(robo, [0, 0, 0])
        self.assertEqual(calls, [-1]*6 + [1])


class FixedIntrinsicsTest(unittest.TestCase):
    def test_known_intrinsics_and_cache_isolation(self):
        k = [[300, 0, 151], [0, 302, 111], [0, 0, 1]]
        truth = Camera(k, camera().camera_to_world, 320, 240)
        train, checks = sample(truth)
        with tempfile.TemporaryDirectory() as folder:
            opts = dict(cache=Path(folder) / "cache.json", rig="test")
            result = calibrate(train, checks, intrinsics=k, **opts)
            np.testing.assert_array_equal(result.camera.intrinsics, k)
            np.testing.assert_allclose(result.camera.camera_to_world, truth.camera_to_world, atol=1e-7)
            self.assertTrue(calibrate([], checks, intrinsics=k, **opts).reused)
            with self.assertRaises(ValueError):
                calibrate([], checks, **opts)
            with self.assertRaises(ValueError):
                calibrate([], checks, intrinsics=camera().intrinsics, **opts)
            with self.assertRaisesRegex(ValueError, "resolution"):
                calibrate(train, checks, intrinsics=[[600,0,640],[0,600,480],[0,0,1]])

    def test_fixed_recorder_does_not_require_or_leak_simulator_poses(self):
        from contextlib import nullcontext
        from simpleharness.libero_rgb import install_recorder, prompt

        raw = dict(robot0_eef_pos=[0]*3, robot0_eef_quat=[0, 0, 0, 1], robot0_gripper_qpos=[0, 0])
        for name in ('agentview','robot0_eye_in_hand'):
            raw[name+'_image'] = np.zeros((240, 320, 3), dtype=np.uint8)
            raw[name+'_depth'] = np.full((240, 320), .5)
        env = SimpleNamespace(raw_obs=lambda: raw, terminated=False, truncated=False,
                              get_task_language=lambda: "task",
                              get_camera_meta=lambda **kw: dict(depth_near=.1,depth_far=3.))
        store = SimpleNamespace(record_step=lambda **kw: nullcontext(1), get=lambda step: step,
                                save=lambda *args, **kw: None)
        tools = SimpleNamespace()
        opts = dict(dual_rgb=True, pixel_to_3d=True, aligned_depth=True)
        cam = camera()
        recorder = install_recorder(tools, **opts, fixed_agentview=cam)
        tools.dump_state(SimpleNamespace(env=env), store)
        self.assertIs(recorder.camera("agentview",1), cam)
        with self.assertRaisesRegex(ValueError, "agentview only"):
            recorder.camera("wrist",1)
        with self.assertRaises(ValueError):
            install_recorder(tools, fixed_agentview=cam)
        with self.assertRaisesRegex(ValueError, "resolution"):
            install_recorder(tools, **opts, fixed_agentview=Camera(np.eye(3),np.eye(4),2,2))
            tools.dump_state(SimpleNamespace(env=env), store)
        hint = prompt("task",steps=200,turns=30,seconds=500,agentview_only=True,**opts)
        self.assertIn("Only agentview",hint)
