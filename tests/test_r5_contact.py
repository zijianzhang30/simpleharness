"""R5 preview tests with synthetic states, independent of the simulator installation."""
from types import SimpleNamespace
import unittest

import numpy as np

from simpleharness.r5_contact import (
    Reach, bind_contact, forward, matrix, orient, quaternion, rectangle, rotation, solutions,
)


def state():
    joints = np.array([.2, -.2, .4, -.25, -.1, .1])
    p, r = forward(joints)
    axes = rotation([0, 0, 1], -np.pi/2)
    tcp = {arm: dict(xyz=axes@p+[x, 1., .8], quat_wxyz=quaternion(axes@r))
           for arm, x in [('left', .2), ('right', -.2)]}
    return dict(joints_rad={arm: joints for arm in tcp}, tcp=tcp)


class ContactTests(unittest.TestCase):
    def test_round_trip_branches(self):
        rng = np.random.default_rng(72)
        for q in rng.uniform(-2.49, 2.49, (80, 6)):
            xyz, r = forward(q)
            branches = list(solutions(xyz, r))
            self.assertTrue(any(np.allclose(v, q) for v in branches))
            for v in branches:
                p, axes = forward(v)
                np.testing.assert_allclose(p, xyz, atol=1e-9)
                np.testing.assert_allclose(axes, r, atol=1e-9)
                self.assertLessEqual(max(abs(v)), 2.5)

    def test_wxyz(self):
        q = orient([0, 0, -1], [0, 1, 0])
        np.testing.assert_allclose(q, np.array([1, 0, 1, 0])/np.sqrt(2), atol=1e-9)
        np.testing.assert_allclose(matrix(orient([-1, 0, 0], [0, 1, 0])),
                                   np.diag([-1, 1, -1]), atol=1e-9)
        with self.assertRaises(ValueError):
            orient([0, 1, 0], [0, 1, 0])
        with self.assertRaises(ValueError):
            matrix([1, 1, 0, 0])

    def test_preview_and_arc(self):
        r = Reach(state(), 'right')
        np.testing.assert_allclose(r.base, [-.2, 1., .8], atol=1e-9)
        np.testing.assert_allclose(r.check(r.pos), r.joints, atol=1e-9)
        self.assertIsNone(r.check([0., 0., 20.]))
        with self.assertRaises(ValueError):
            r.check([np.nan, 0., 0.])
        options = r.candidates(r.pos, r.r[:, 0], r.r[:, 1])
        self.assertTrue(1 <= len(options) <= 4)
        for q in options:
            self.assertIsNotNone(r.check(r.pos, q))
        p, q = r.arc(r.pos-[.01, 0, 0], [0, 0, 2], 90, rise=.003)
        np.testing.assert_allclose(p, r.pos+[-.01, .01, .003])
        np.testing.assert_allclose(matrix(q), rotation([0, 0, 1], np.pi/2)@r.r, atol=1e-9)

    def test_pair_checked_before_dispatch(self):
        moves = []
        robo = SimpleNamespace(state=state, sync=lambda *args: moves.append(args))
        bind_contact(robo)
        reach = robo.reach('left')
        center = reach.pos[:2]-[.2, 0]
        with self.assertRaisesRegex(ValueError, 'no action sent'):
            robo.pair(center, 1, shift=[1, 1])
        self.assertEqual(moves, [])
        robo.pair(center, 1)
        self.assertEqual(len(moves), 1)
        for (p, q), arm, sign in zip(moves[0], ('left', 'right'), (1, -1)):
            r = robo.reach(arm)
            np.testing.assert_allclose(matrix(q), r.r, atol=1e-9)
            np.testing.assert_allclose(p[2], r.pos[2])
            np.testing.assert_allclose(p[1], r.pos[1]+sign*.2*np.sin(np.deg2rad(1)))

    def test_fit_unordered_surface(self):
        xy = np.mgrid[-.11:.11:51j, -.07:.07:41j].reshape(2, -1).T
        r = rotation([0, 0, 1], np.deg2rad(132))
        xy = xy @ r[:2, :2].T + [.15, .8]
        points = np.column_stack([xy, np.ones(len(xy))])
        center, lengths, angle = rectangle(np.vstack([points, [np.nan, 0., 1.]]))
        np.testing.assert_allclose(center, [.15, .8], atol=.001)
        np.testing.assert_allclose(lengths, [.22, .14], atol=.006)
        self.assertAlmostEqual(angle, 132, delta=1.)
        with self.assertRaises(ValueError):
            rectangle(points[:5])
