"""Exercise depth-only swing tracking with known motion and occlusion."""
import unittest
from types import SimpleNamespace

import numpy as np

from simpleharness.geometry import Camera
from simpleharness.r5_contact import ry, quaternion
from simpleharness.r5_pivot import watch, pivot


class PivotTests(unittest.TestCase):
    def setUp(self):
        self.cam = Camera([[900,0,160],[0,900,80],[0,0,1]],np.eye(4),320,160)
        a,b = np.mgrid[.03:.11:.0015,-.005:.005:.0015]
        self.patch = np.stack([a,b,np.ones_like(a)],-1).reshape(-1,3)
        self.before = self.state(4, np.eye(3), [0,0,1])
        self.center = [.1,0,1.]
        self.frame = SimpleNamespace(step=4,xyz=lambda:self.patch.copy())

    def state(self,step,r,origin):
        pos = origin-.010*r[:,0]
        return dict(step=step,tcp={'right':dict(xyz=pos.tolist(),quat_wxyz=quaternion(r))})

    def render(self,angle,holder=0,offset=(0.,0.,0.)):
        z = np.full((160,320),1.4)
        r = ry(np.deg2rad(holder))
        m = r @ ry(np.deg2rad(angle))
        dest = np.array([0,0,1])+offset
        p = (self.patch-[0,0,1])@m.T+dest
        uv = p@self.cam.intrinsics.T
        x,y = np.rint(uv[:,:2]/uv[:,2:]).astype(int).T
        np.minimum.at(z,(y,x),p[:,2])
        return (self.state(54,r,dest), SimpleNamespace(step=54,depth=z,calibration=self.cam),
                m,dest+m[:,0]*.1)

    def test_both_signs_and_rigid_pose(self):
        for angle in (-22,0,13):
            after,frame,m,c = self.render(angle,7,[.002,.004,-.003])
            states = iter([self.before,after])
            tracker = watch(lambda:next(states),'right',self.center,self.frame)
            v = tracker(frame)
            self.assertEqual(v['visual'],'supported')
            self.assertEqual(v['pivot_deg'],angle)
            np.testing.assert_allclose(v['rotation'],m,atol=1e-12)
            np.testing.assert_allclose(v['center'],c,atol=1e-12)

    def test_ambiguous_depth_or_boundary_has_no_estimate(self):
        for kind in ('near','missing','boundary'):
            after,frame,_,_ = self.render(40)
            if kind!='boundary':
                frame.depth[:]=.8 if kind=='near' else np.nan
            v = pivot(self.patch,self.center,self.before,after,frame)
            self.assertEqual(v['visual'],'unknown')
            for k in ('center','rotation','pivot_deg'):
                self.assertIsNone(v[k])

    def test_reject_stale_or_empty(self):
        after,frame,_,_ = self.render(20)
        with self.assertRaises(ValueError):
            watch(lambda:after,'right',self.center,self.frame)
        with self.assertRaises(ValueError):
            watch(lambda:self.before,'right',self.center,self.frame,points=[])
        with self.assertRaises(ValueError):
            pivot(self.patch,self.center,self.before,after,self.frame)
        with self.assertRaises(ValueError):
            pivot(self.patch,[0,.03,1],self.before,after,frame)
