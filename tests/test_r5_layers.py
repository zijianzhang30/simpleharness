import unittest

import numpy as np

from simpleharness.r5_layers import visible_layers


class LayerTests(unittest.TestCase):
    def test_filter_duplicate_and_missing_depth(self):
        data = np.array([[.001, .001, 1.], [.0011, .001, 1.], [.007, 0., 1.],
                         [0., .02, .98], [0., .01, .95], [0., .02, np.nan],
                         [.2, .3, .98], [np.nan, 0., 1.]])
        for p in (data, data.reshape(2,4,3)):
            np.testing.assert_allclose(visible_layers(p, [0.,0.], .1, 1., .98), [18e-6,9e-6])
        self.assertEqual(visible_layers(data, [1.,1.], .1, 1., .98), (0.,0.))

    def test_disjoint_and_finite(self):
        for t,b in [(1.,1.), (.9, 1.), (1.,.999), (np.nan,.98)]:
            with self.assertRaises(ValueError):
                visible_layers(np.zeros((5,3)), [0.,0.], .1, t,b)
