"""Offline calibration and historical wrist pose checks. NumPy only."""
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest

import numpy as np

from simpleharness.geometry import Camera
from simpleharness.libero_rgb import install_recorder
from simpleharness.wrist_calibration import WristMount, correspondences, fit_mount, hand_pose


K = np.array([[40., 0, 16], [0, 40., 16], [0, 0, 1]])
IDENTITY = (0., 0., 0., 1.)
QUARTER = (0., 0., 2**-.5, 2**-.5)


def rig():
    pose = np.eye(4)
    pose[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    pose[:3, 3] = [.04, 0, -.1]
    return WristMount(Camera(K, pose, 32, 32))


class WristCalibrationTest(unittest.TestCase):
    def test_recover_known_mount_with_mismatches(self):
        rng = np.random.default_rng(9)
        pairs, ids = [], []
        expected = rig()
        for step in range(9):
            pos = rng.normal(0, .1, 3)
            q = QUARTER if step % 2 else IDENTITY
            world = expected.at(pos, q)
            x = rng.uniform(-.08, .08, (6, 3)) + [0., 0., .32]
            y = (np.c_[x, np.ones(len(x))] @ world.camera_to_world.T)[:, :3]
            y[3:] = rng.normal(size=(3, 3))
            pairs.extend(correspondences(np.c_[x, y], pos, q))
            ids.extend([step] * len(x))
        actual, support = fit_mount(pairs, ids, K, 32, 32)
        self.assertEqual(len(support), 27)
        np.testing.assert_allclose(actual.relative.camera_to_world, expected.relative.camera_to_world,
                                   atol=1e-9)

    def test_refuse_weak_or_degenerate_inputs(self):
        x = np.zeros((30, 3))
        x[:, 0] = np.arange(30) * .03
        with self.assertRaisesRegex(ValueError, "too few"):
            fit_mount(np.c_[x, x], np.zeros(30, int), K, 32, 32)
        with self.assertRaisesRegex(ValueError, "non-collinear"):
            fit_mount(np.c_[x, x], np.arange(30), K, 32, 32)
        for q in ([0, 0, 0, 0], [np.nan, 0, 0, 1], [1, 0, 0, 1]):
            with self.assertRaises(ValueError):
                hand_pose([0, 0, 0], q)

    def test_rig_id_and_snapshot_pose(self):
        with TemporaryDirectory() as folder:
            f = Path(folder) / "rig.json"
            rig().save(f, "panda-left")
            with self.assertRaisesRegex(ValueError, "rig"):
                WristMount.load(f, "panda-right")
            wrist = WristMount.load(f, "panda-left")
        calibrated = wrist.at([.2, .3, .4], QUARTER)
        np.testing.assert_allclose(calibrated.back_project((16, 16), .2), [.2, .34, .5])
        np.testing.assert_allclose(calibrated.back_project((16, 18), .2), [.19, .34, .5])

    def test_recorder_uses_each_exposure_without_renderer_poses(self):
        tools = NS()
        opts = dict(dual_rgb=True, aligned_depth=True, pixel_to_3d=True, wrist_mount=rig())
        with self.assertRaisesRegex(ValueError, "fixed_agentview"):
            install_recorder(tools, **opts)
        fixed = Camera(K, np.eye(4), 32, 32)
        readings = install_recorder(tools, **opts, fixed_agentview=fixed)
        raw = dict(robot0_eef_pos=[0, 0, 0], robot0_eef_quat=IDENTITY, robot0_gripper_qpos=[0, 0])
        for name in ("agentview", "robot0_eye_in_hand"):
            raw[name+"_image"] = np.zeros((32, 32, 3), np.uint8)
            raw[name+"_depth"] = np.full((32, 32), .5)
        env = NS(raw_obs=lambda: raw, terminated=False, truncated=False,
                 get_camera_meta=lambda **kw: dict(depth_near=.01, depth_far=10.),
                 get_task_language=lambda: "test")
        store = NS(record_step=lambda **kw: nullcontext(step), get=lambda s: s,
                   save=lambda *args, **kw: None)
        step = 1
        tools.dump_state(NS(env=env), store)
        step = 2
        raw.update(robot0_eef_pos=[.2, .3, .4], robot0_eef_quat=QUARTER)
        tools.dump_state(NS(env=env), store)
        self.assertIs(readings.camera("agentview", 2), fixed)
        for i, xyz in [(2, [.2, .34, .5]), (1, [.04, 0., .1])]:
            np.testing.assert_allclose(readings.camera("wrist", i).back_project((16, 16), .2), xyz)
        raw["robot0_eye_in_hand_image"] = np.zeros((16, 16, 3), np.uint8)
        raw["robot0_eye_in_hand_depth"] = np.full((16, 16), .5)
        with self.assertRaisesRegex(ValueError, "wrist calibration resolution"):
            tools.dump_state(NS(env=env), store)
