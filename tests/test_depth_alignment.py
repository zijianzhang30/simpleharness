"""Synthetic, synchronized RGB-D pairs with known metric geometry."""
from dataclasses import replace
import unittest
import numpy as np

from simpleharness.manipulation import so3
from simpleharness.perception.geometry import Camera
from simpleharness.perception.depth_alignment import DepthPair, refine_depth
from simpleharness.perception.wrist_calibration import WristMount


def render(camera, flat=False):
    """Analytic optical depth of a plane and three spheres."""
    y, x = np.indices((camera.height, camera.width))
    rays = np.stack((x, y, np.ones_like(x)), axis=-1) @ np.linalg.inv(camera.intrinsics).T
    origin = camera.camera_to_world[:3, 3]
    directions = rays @ camera.camera_to_world[:3, :3].T
    distances = (.81-origin[2])/directions[..., 2]
    if flat:
        return distances
    aa = (directions**2).sum(axis=2)
    for center, radius in [([-.13, -.07, .57], .10), ([.10, .06, .65], .13),
                           ([.14, -.13, .53], .055)]:
        offset = origin-center
        bb = (directions*offset).sum(axis=2)
        discriminant = bb**2 - aa*(offset@offset - radius**2)
        hit = (-bb-np.sqrt(np.maximum(discriminant, 0)))/aa
        distances = np.where(discriminant > 0, np.minimum(distances, hit), distances)
    return distances


def shifted(camera, translation, rotation):
    pose = camera.camera_to_world.copy()
    pose[:3, 3] += translation
    pose[:3, :3] = so3.exp(rotation) @ pose[:3, :3]
    return replace(camera, camera_to_world=pose)


class AlignmentTests(unittest.TestCase):
    def setUp(self):
        self.fixed = Camera([[105, 0, 48], [0, 105, 48], [0, 0, 1]], np.eye(4), 96, 96)
        self.wrist = WristMount(Camera([[100, 0, 46], [0, 100, 44], [0, 0, 1]], np.eye(4), 92, 88))
        self.estimate = {'A': shifted(self.fixed, [.003, -.002, -.003], [.004, .005, .003])}
        self.mount = WristMount(shifted(self.wrist.relative, [-.002, .002, .001], [.005, -.004, 0]))

    def samples(self, count=15, flat=False):
        fixed = render(self.fixed, flat)
        rng = np.random.default_rng(31)
        for i in range(count):
            q = rng.uniform(-.105, .105, size=3)
            quat = (*q, np.sqrt(1-q@q))
            xyz = tuple(rng.uniform([-.09, -.07, .04], [.09, .07, .15]))
            wrist = self.wrist.at(xyz, quat)
            yield DepthPair(str(i), 'A', xyz, quat, fixed, render(wrist, flat))

    def test_refines_poses_without_changing_inputs(self):
        samples = list(self.samples())
        original = self.mount.relative.camera_to_world.copy()
        fit = refine_depth(self.estimate, self.mount, samples[:11], samples[11:])
        self.assertGreaterEqual(fit.support['A'], 8)
        self.assertEqual(fit.checks['A']['frames'], 4)
        self.assertLess(fit.checks['A']['after_m'], .35*fit.checks['A']['before_m'])
        for camera in (fit.fixed['A'], fit.wrist.relative):
            self.assertLess(np.linalg.norm(camera.camera_to_world[:3, 3]), .002)
            self.assertLess(np.linalg.norm(so3.log(camera.camera_to_world[:3, :3])), .004)
        np.testing.assert_array_equal(self.mount.relative.camera_to_world, original)

    def test_reject_duplicate_or_static_poses(self):
        pair = next(self.samples(1))
        with self.assertRaisesRegex(ValueError, 'Repeated'):
            refine_depth(self.estimate, self.mount, [pair]*10, [])
        with self.assertRaisesRegex(ValueError, 'rotation'):
            refine_depth(self.estimate, self.mount, [replace(pair, exposure=str(i)) for i in range(8)], [])

    def test_reject_plane_only_or_missing_depth(self):
        samples = list(self.samples(9, flat=True))
        for frames in (samples, [replace(s, wrist_depth=np.full_like(s.wrist_depth, np.nan)) for s in samples]):
            with self.assertRaisesRegex(ValueError, 'degenerate'):
                refine_depth(self.estimate, self.mount, frames, [])

    def test_cannot_reuse_training_for_check(self):
        pairs = list(self.samples(10))
        with self.assertRaisesRegex(ValueError, 'Repeated'):
            refine_depth(self.estimate, self.mount, pairs, pairs)

    def test_invalid_shape(self):
        pair = next(self.samples(1))
        with self.assertRaisesRegex(ValueError, 'shape'):
            refine_depth(self.estimate, self.mount, [replace(pair, wrist_depth=pair.fixed_depth)], [])
