import unittest

import numpy as np

from simpleharness.geometry import Camera
from simpleharness.heightmap import heightmap


class HeightMapTests(unittest.TestCase):
    def setUp(self):
        self.camera = Camera(np.eye(3), np.eye(4), 3, 2)

    def test_grid_orientation_and_missing_samples(self):
        depth = np.array([[1., 1., np.nan], [1., 0., np.inf]])
        h = heightmap(self.camera, depth, (0., 0.), n=3, cell_m=1)
        np.testing.assert_equal(h.z, [[np.nan]*3, [np.nan, 1., 1.], [np.nan, 1., np.nan]])
        self.assertEqual(h.xy(2, 0), (1., -1.))
        self.assertFalse(h.z.flags.writeable)
        self.assertIn("?", repr(h))
        self.assertIn("No observed", repr(heightmap(self.camera, depth, (10, 10))))

    def test_highest_visible_z_and_half_open_boundary(self):
        camera = Camera(np.diag([10., 10., 1.]), np.eye(4), 3, 2)
        h = heightmap(camera, np.array([[1., 2., 1.], [1., -1., 1.]]), (0, 0), n=3, cell_m=1)
        self.assertEqual(h.z[1, 1], 2.)
        self.assertEqual(np.isfinite(h.z).sum(), 1)
        h = heightmap(self.camera, np.ones((2, 3)), (1.5, 0), n=3, cell_m=1)
        np.testing.assert_equal(h.z[:, 1], [1., 1., 1.])
        h = heightmap(self.camera, np.ones((2, 3)), (-1.5, 0), n=3, cell_m=1)
        self.assertFalse(np.isfinite(h.z).any())

    def test_agrees_with_scalar_projection_for_rotated_camera(self):
        pose = [[0, -1, 0, .1], [0, 0, -1, .2], [1, 0, 0, .3], [0, 0, 0, 1]]
        camera = Camera([[50, 2, 1], [0, 60, 0], [0, 0, 1]], pose, 3, 2)
        depth = np.full((2, 3), np.nan)
        depth[1, 2] = .5
        x, y, z = camera.back_project((1, 2), .5)
        h = heightmap(camera, depth, (x, y))
        self.assertAlmostEqual(h.z[20, 20], z)
        self.assertEqual(h.xy(20, 20), (x, y))
        with self.assertRaises(ValueError):
            h.xy(0, -1)

    def test_reject_bad_geometry(self):
        for kw in (dict(n=4), dict(n=True), dict(n=83), dict(cell_m=np.nan), dict(cell_m=0)):
            with self.assertRaises((TypeError, ValueError)):
                heightmap(self.camera, np.ones((2, 3)), (0., 0.), **kw)
        with self.assertRaises(ValueError):
            heightmap(self.camera, np.ones((3, 2)), (0, 0))
        with self.assertRaises(ValueError):
            heightmap(self.camera, np.ones((2, 3)), (0, np.inf))
