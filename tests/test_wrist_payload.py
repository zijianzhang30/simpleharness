"""Paired depth from a calibrated static camera and a translating hand."""
from types import SimpleNamespace as NS
import unittest

import numpy as np

from simpleharness.geometry import Camera
from simpleharness.payload import estimate_payload
from simpleharness.planning import PlanRejected


class WristPayloadTests(unittest.TestCase):
    def setUp(self):
        k = [[250, 0, 64], [0, 250, 64], [0, 0, 1]]
        self.cam = Camera(k, np.eye(4), 128, 128)
        def exposure(step, x):
            state = NS(step=step, eef_pos=(x, 0., .96), eef_quat=(0, 0, 0, 1), gripper_opening=.04)
            pose = np.eye(4)
            pose[0, 3] = x
            fixed = np.full((128, 128), 1.5)
            # The new position was previously occluded by another surface
            # at almost the same depth. A neighbor remains static.
            fixed[59:70, 84:101] = 1.
            fixed[55:74, 110:117] = 1.
            wrist = np.full_like(fixed, 1.4+.1*step)
            wrist[59:70, 64:81] = 1.
            return state, [(self.cam, fixed), (Camera(k, pose, 128, 128), wrist)]
        self.first, self.old = exposure(1, -.08)
        self.last, self.new = exposure(2, .08)
        self.old[0][1][59:70, 44:61] = 1.

    def estimate(self):
        return estimate_payload((self.first, self.old), self.last, self.new)

    def test_wrist_corroborates_vacated_region_and_keeps_neighbor(self):
        with self.assertRaises(PlanRejected):
            estimate_payload((self.first, self.old[:1]), self.last, self.new[:1])
        p = self.estimate()
        self.assertGreater(p.wrist_count, 0)
        self.assertEqual(sum(p.obstacles[:, 2] == 1.), 19*7)
        residual = np.linalg.norm(p.samples[:, None]-p.spheres[:, :3], axis=2)-p.spheres[:, 3]
        self.assertTrue((residual.min(axis=1) < 0).all())

    def test_hole_or_occlusion_does_not_prove_motion(self):
        for z in (np.nan, .87, .999):
            self.new[0][1][59:70, 44:61] = z
            with self.assertRaises(PlanRejected):
                self.estimate()

    def test_stale_or_miscalibrated_wrist_rejected(self):
        current = self.new[1]
        self.new[1] = self.old[1][0], current[1]
        with self.assertRaises(PlanRejected):
            self.estimate()
        self.new[1] = current[0], self.old[1][1]
        with self.assertRaises(PlanRejected):
            self.estimate()

    def test_wrist_must_see_the_same_region(self):
        self.new[1][1][59:70, 64:81] = 1.6
        with self.assertRaises(PlanRejected):
            self.estimate()

    def test_wrist_cannot_overrule_gap_or_missing_view(self):
        self.last.gripper_opening = .001
        with self.assertRaises(PlanRejected):
            self.estimate()
        self.last.gripper_opening = .04
        with self.assertRaises(PlanRejected):
            estimate_payload((self.first, self.old), self.last, self.new[:1])

    def test_fixed_success_does_not_change(self):
        self.old[0][1][59:70, 84:101] = 1.5
        a = estimate_payload((self.first, self.old[:1]), self.last, self.new[:1])
        b = self.estimate()
        self.assertEqual(b.wrist_count, 0)
        np.testing.assert_array_equal(a.spheres, b.spheres)
        np.testing.assert_array_equal(a.obstacles, b.obstacles)
