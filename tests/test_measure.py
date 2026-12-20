import unittest
from types import SimpleNamespace
import numpy as np
from simpleharness.geometry import Camera
from simpleharness.measure import measure_region
from simpleharness.rgb import bind_rgb
from simpleharness.libero_rgb import prompt, MEASURE_HINT


class MeasureTests(unittest.TestCase):
    def setUp(self):
        pose = np.eye(4)
        pose[:3, 3] = [1, 2, 3]
        self.cam = Camera(np.diag([100., 100., 1.]), pose, 20, 10)
        self.depth = np.ones((10, 20))

    def test_visible_coordinates(self):
        _, _, r = measure_region(self.cam, self.depth, (2, 4, 6, 16), (4, 4))
        np.testing.assert_allclose(r.center, [1.095, 2.035, 4])
        np.testing.assert_allclose(r.size, [.11, .03, 0])
        self.assertAlmostEqual(r.yaw, 0.)
        self.assertEqual(r.points.shape, (48, 3))
        np.testing.assert_allclose(r.points[0], self.cam.back_project((2, 4), 1.))
        with self.assertRaises(ValueError):
            r.points.setflags(write=True)
        self.assertNotIn("array", repr(r))
        self.assertIsNone(measure_region(self.cam, self.depth, (0, 0, 8, 8))[2].yaw)

    def test_filtered(self):
        self.depth[0, :4] = [0., np.inf, np.nan, -1.]
        self.assertIsNone(measure_region(self.cam, self.depth, (0, 0, 1, 8))[2])
        self.assertIsNone(measure_region(self.cam, self.depth, (0, 0, 5, 8), (0, 2))[2])
        for box in [(0,0,11,1), (-1,0,1,5), (0,1,1,1), (0,0,1.,3), (True,1,2,3)]:
            with self.assertRaises((TypeError, ValueError)):
                measure_region(self.cam, self.depth, box)
        with self.assertRaises(ValueError):
            measure_region(self.cam, self.depth, (0,0,5,8), (2,1))

    def test_opt_in(self):
        h = SimpleNamespace(_globals={}, robo=SimpleNamespace())
        with self.assertRaises(ValueError):
            bind_rgb(h, region_measure=True)
        opts = dict(steps=520, turns=40, seconds=7200, adaptive_motion=True, dual_rgb=True,
                    aligned_depth=True, pixel_to_3d=True, paired_cells=True, segment_cells=True,
                    six_dof=True, enable_heightmap=False)
        self.assertEqual(prompt("x", region_measure=True, **opts).replace(MEASURE_HINT, ""), prompt("x", **opts))
