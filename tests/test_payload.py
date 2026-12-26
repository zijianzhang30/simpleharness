import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np

from simpleharness.geometry import Camera
from simpleharness.payload import estimate_payload
from simpleharness.manipulation.payload import Payload, recheck_raised_payload
from simpleharness.planning import PlanRejected


class PayloadTests(unittest.TestCase):
    def setUp(self):
        # One pixel = 4 mm at the test surface. Tool rotates +90 degrees and
        # translates +160 mm in X. The static neighbor does not follow it.
        self.cam = Camera([[250, 0, 64], [0, 250, 64], [0, 0, 1]], np.eye(4), 128, 128)
        self.first = NS(step=4, eef_pos=(-.08, 0, .96), eef_quat=(0, 0, 0, 1), gripper_opening=.03)
        self.last = NS(step=5, eef_pos=(.08, 0, .96), eef_quat=(0, 0, 2**-.5, 2**-.5),
                       gripper_opening=.03)
        self.a = np.full((128, 128), 1.5)
        self.a[52:77, 100:105] = 1.
        self.b = self.a.copy()
        self.a[59:70, 44:61] = 1.
        self.b[64:81, 79:90] = 1.

    def estimate(self):
        return estimate_payload((self.first, [(self.cam, self.a)]), self.last, [(self.cam, self.b)])

    def test_short_vertical_recheck_requires_new_observed_geometry(self):
        samples = np.array([[i*.004,j*.004,.04] for i in range(-4,5) for j in range(-4,5)])
        obstacles = np.array([[.1, .1, .80], [.1, .07, .80]])
        start = NS(step=1, eef_pos=(0.,0.,.9), eef_quat=(0,0,0,1), gripper_opening=.022)
        lifted = NS(step=2, eef_pos=(0.,0.,.937), eef_quat=start.eef_quat, gripper_opening=.02)
        points = np.vstack((samples+lifted.eef_pos, obstacles))
        near = np.arange(len(points)) < len(samples)
        envelope = np.array([[0.,0.,.04,.03]])
        previous = Payload(obstacles,samples,envelope,1.)
        observed = (points, points-lifted.eef_pos, np.zeros(len(points),dtype=bool), near)
        with patch('simpleharness.manipulation.payload._observe',return_value=observed):
            result = recheck_raised_payload(start,previous,lifted,None)
            np.testing.assert_array_equal(result.obstacles, obstacles)
            self.assertEqual(result.support,1.)
            with self.assertRaisesRegex(PlanRejected,'fixed geometry'):
                recheck_raised_payload(start,Payload(points,samples,envelope,1.),lifted,None)
            with self.assertRaisesRegex(PlanRejected,'stable grasp'):
                recheck_raised_payload(start,previous,NS(**(vars(lifted) | {'gripper_opening': .01})),None)

    def test_moving_object_and_fixed_obstacle(self):
        result = self.estimate()
        self.assertEqual(len(result.samples), 17*11)
        self.assertEqual(result.support, 1.)
        self.assertEqual(sum(result.obstacles[:, 2] == 1.), 25*5)
        self.assertLessEqual(len(result.spheres), 4)
        clearance = np.linalg.norm(result.samples[:, None]-result.spheres[:, :3], axis=2)
        self.assertTrue((np.min(clearance-result.spheres[:, 3], axis=1) <= -.00499).all())

    def test_stationary_scene_cannot_attach_even_with_plausible_gap(self):
        self.a = self.b.copy()
        with self.assertRaisesRegex(PlanRejected, "moving depth"):
            self.estimate()

    def test_wrong_motion_cannot_attach(self):
        self.last.eef_quat = (0, 0, 1, 0)
        with self.assertRaises(PlanRejected):
            self.estimate()

    def test_invalid_baseline_or_grip(self):
        for gap in (.001, .05, .08, np.nan):
            self.last.gripper_opening = gap
            with self.assertRaises(PlanRejected):
                self.estimate()
        self.last.gripper_opening = .03
        self.last.step = 4
        with self.assertRaises(PlanRejected):
            self.estimate()
        self.last.step = 5
        self.last.eef_pos = self.first.eef_pos
        with self.assertRaises(PlanRejected):
            self.estimate()

    def test_fingers_alone_do_not_supply_evidence(self):
        self.a.fill(1.5)
        self.b.fill(1.5)
        self.a[54:75, 41:48] = 1.
        self.b[61:68, 74:95] = 1.
        self.first.eef_pos = (-.08, 0, 1.)
        self.last.eef_pos = (.08, 0, 1.)
        with self.assertRaises(PlanRejected):
            self.estimate()

    def test_cropped_object(self):
        self.b.fill(1.5)
        self.b[64:81, 117:] = 1.
        self.last.eef_pos = (.232, 0, .96)
        with self.assertRaisesRegex(PlanRejected, "clipped"):
            self.estimate()

    def test_no_depth(self):
        for image in (self.a, self.b):
            saved = image.copy()
            image.fill(np.nan)
            with self.assertRaises(PlanRejected):
                self.estimate()
            image[:] = saved

    def test_no_background(self):
        self.b[self.b > 1.] = 0
        self.b[:, 99:] = 0
        with self.assertRaisesRegex(PlanRejected, "background"):
            self.estimate()
