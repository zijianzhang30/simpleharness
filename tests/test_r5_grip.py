from types import SimpleNamespace
import unittest

import numpy as np

from simpleharness.geometry import Camera
from simpleharness.r5_grip import GripMonitor, follow


class GripTests(unittest.TestCase):
    def test_two_hands_and_loss_during_other_motion(self):
        m = GripMonitor()
        gap = dict(right=.144, left=.9)
        r = m.update('gripper', ['right', 0], 'completed', gap)
        self.assertEqual(r['right']['signal'], 'residual_gap')
        gap.update(left=.18, right=.002)
        r = m.update('gripper', ['left', 0], 'completed', gap)
        self.assertEqual(r['left']['signal'], 'residual_gap')
        self.assertEqual(r['right']['signal'], 'gap_shrank')
        r = m.update('gripper', ['left', 1], 'rejected', gap)
        self.assertEqual(r['left']['signal'], 'similar_gap')
        gap.update(left=.3)
        self.assertEqual(m.update('sync', [], 'completed', gap)['left']['signal'], 'gap_grew')
        self.assertNotIn('left', m.update('gripper', ['left', 1], 'completed', gap))

    def test_closure_uncertainty(self):
        for gap, status, signal in [(.0006, 'completed', 'near_closed'),
                                    (.03, 'completed', 'uncertain'),
                                    (.14, 'action_timeout', 'uncertain'),
                                    (np.nan, 'completed', 'unknown')]:
            m = GripMonitor()
            item = m.update('gripper', ['right', 0], status, dict(right=gap))
            self.assertEqual(item['right']['signal'], signal)
            self.assertFalse(m.reference)


class MotionTests(unittest.TestCase):
    def setUp(self):
        c = Camera([[100,0,50],[0,100,50],[0,0,1]], np.eye(4), 100, 100)
        self.frame = SimpleNamespace(step=2, calibration=c, depth=np.full((100,100), 1.5))
        self.patch = np.array([c.back_project((y,x), 1.) for y in range(40,50)
                               for x in range(40,50)])
        def pose(step, x):
            return dict(step=step, tcp=dict(right=dict(xyz=[x,0,1], quat_wxyz=[1,0,0,0])))
        self.before = pose(1, 0)
        self.after = pose(2, .2)

    def check(self, signal='similar_gap'):
        return follow(self.patch, self.before, self.after, self.frame, dict(right=dict(signal=signal)))

    def test_motion_and_conflict(self):
        self.frame.depth[40:50,60:70] = 1.
        self.assertEqual(self.check()['visual'], 'followed')
        self.assertTrue(self.check()['consistent'])
        self.assertFalse(self.check('gap_shrank')['consistent'])
        self.frame.depth[40:50,40:50] = 1.
        self.assertEqual(self.check()['visual'], 'unknown')
        self.frame.depth[40:50,60:70] = 1.5
        self.assertEqual(self.check()['visual'], 'stationary')
        self.assertFalse(self.check()['consistent'])

    def test_occlusion_missing_stale_and_duplicates(self):
        self.frame.depth[40:50,60:70] = 1.
        for z in (.8, np.nan, np.inf, 0.):
            self.frame.depth[40:50,40:50] = z
            self.assertEqual(self.check()['visual'], 'unknown')
        self.frame.depth[40:50,40:50] = 1.5
        self.patch[:] = self.patch[0]
        self.assertFalse(self.check()['consistent'])
        self.frame.step = 1
        with self.assertRaises(ValueError):
            self.check()

    def test_rotation(self):
        self.after['tcp']['right'].update(xyz=[0,0,1], quat_wxyz=[0,0,0,1])
        self.frame.depth[51:61,51:61] = 1.
        self.assertTrue(self.check()['consistent'])

    def test_pivot_is_not_a_rigid_carry(self):
        from simpleharness.r5_contact import ry
        p = (self.patch - [0,0,1]) @ ry(np.deg2rad(15)).T + [.2,0,1]
        for point in p:
            y, x, z = self.frame.calibration.project(point)
            self.frame.depth[round(y),round(x)] = z
        self.assertEqual(self.check()['visual'], 'possible_pivot')
        self.assertEqual(self.check()['pivot_deg'], 15)
        self.assertFalse(self.check()['consistent'])

    def test_short_motion_and_invalid(self):
        self.after['tcp']['right']['xyz'] = [.004,0,1]
        self.assertEqual(self.check()['visual'], 'unknown')
        self.patch[:] = np.nan
        with self.assertRaises(ValueError):
            self.check()
