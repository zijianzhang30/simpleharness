import unittest

import numpy as np

from simpleharness.manipulation import so3
from simpleharness.manipulation.carry_review import review_transfer


class CarryReviewTests(unittest.TestCase):
    def review(self, obstacles, start=(0., 0., .1), end=(.20, 0., .1), **opts):
        return review_transfer([[0., 0., -.06]], obstacles, start, np.eye(3), end, **opts)

    def test_payload_low_point_reaches_obstacle_before_tool(self):
        result = self.review([[.10, 0, .04]])
        self.assertEqual(result.status, 'visible_conflict')
        self.assertGreater(result.first_fraction, .3)
        self.assertLess(result.first_fraction, .6)
        self.assertEqual(result.lift_m, .02)
        self.assertEqual(result.obstacle_xyz, (.1, 0., .04))

    def test_a_lift_must_also_have_visible_clearance(self):
        # A higher path would avoid the first point but would lift through the second.
        result = self.review([[.1, 0, .04], [0, 0, .06]])
        self.assertEqual(result.status, 'visible_conflict')
        self.assertIsNone(result.lift_m)
        self.assertIsNone(self.review([[.1, 0, .04]], max_lift=.0199).lift_m)

    def test_start_proximity_and_vertical_contact_give_no_height_hint(self):
        near = self.review([[0, 0, .04]])
        self.assertEqual(near.status, 'near_at_start')
        self.assertIsNone(near.lift_m)
        vertical = self.review([[0, 0, 0]], end=(0, 0, .06))
        self.assertEqual(vertical.status, 'visible_conflict')
        self.assertIsNone(vertical.lift_m)

    def test_rotation_and_between_sample_conflict(self):
        # +X on the tool maps to +Y in the world. Obstacle lies halfway between
        # two samples along the 10 mm transfer and 0.9 mm outside the centreline.
        rotation = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
        args = ([[.04, 0, 0]], [[.005, .0409, .1]], [0, 0, .1])
        hit = review_transfer(*args, rotation, [.01, 0, .1], margin=.001)
        self.assertNotEqual(hit.status, 'no_visible_conflict')
        empty = review_transfer(*args, np.eye(3), [.01, 0, .1], margin=.001)
        self.assertEqual(empty.status, 'no_visible_conflict')
        self.assertIsNone(empty.lift_m)

    def test_sweep_catches_conflict_caused_only_by_turning(self):
        rotation = so3.exp([0., 0., np.pi/2])
        sample = [[.08, 0., -.02]]
        offset = .08/np.sqrt(2)
        obstacle = [[.1+offset, offset, .08]]
        options = dict(margin=.002)
        straight = review_transfer(sample, obstacle, [0, 0, .1], np.eye(3),
                                   [.2, 0, .1], **options)
        turning = review_transfer(sample, obstacle, [0, 0, .1], np.eye(3),
                                  [.2, 0, .1], target_rotation=rotation, **options)
        self.assertEqual(straight.status, 'no_visible_conflict')
        self.assertEqual(turning.status, 'visible_conflict')
        self.assertLess(abs(turning.first_fraction-.5), .06)
        self.assertEqual(turning.lift_m, .01)

    def test_reject_missing_or_invalid_inputs(self):
        for points in ([], [[float('nan'), 0, 0]], [0, 0, 0]):
            with self.assertRaises(ValueError):
                self.review(points)
        with self.assertRaises(ValueError):
            self.review([[0, 0, 0]], end=(0., 0., .1))
        with self.assertRaises(ValueError):
            review_transfer([[0]*3], [[0]*3], [0]*3, -np.eye(3), [0, .1, 0])
