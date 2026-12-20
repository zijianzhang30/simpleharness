import unittest
import numpy as np

from simpleharness.r5_fit import inliers
from simpleharness.r5_shaft import cylinder


class PatchSelectionTests(unittest.TestCase):
    def patch(self, span=2., count=25):
        x,theta=np.meshgrid(np.linspace(.1,.14,count),np.linspace(-span/2,span/2,count))
        return np.column_stack([x.ravel(),.005*np.sin(theta.ravel()),.005*np.cos(theta.ravel())])

    def test_clean_and_dirty(self):
        clean=self.patch()
        block=clean[:40]+[0.,.018,-.009]
        x=np.vstack([clean,block])
        for sign in (1,-1):
            a=[sign,0,0]
            supported=inliers(x,a)
            np.testing.assert_array_equal(supported,clean)
            center,radius,_=cylinder(supported,a)
            np.testing.assert_allclose(center,[.12,0,0],atol=1e-10)
            self.assertAlmostEqual(radius,.005)

    def test_narrow_and_empty(self):
        for patch in (self.patch(span=.4),[],np.zeros((60,3)),np.ones((10,3))):
            with self.assertRaises(ValueError):
                inliers(patch,[1,0,0])

    def test_large_patch(self):
        x=self.patch(count=84)
        np.testing.assert_array_equal(x,inliers(x,[1,0,0]))
