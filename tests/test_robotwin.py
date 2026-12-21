import unittest

import numpy as np

from simpleharness.robotwin import ARMS, Controller, orientation, resample


class FakeSim:
    def __init__(self):
        self.step = 0
        self.actions = []
        self.pictures = 0

    def status(self):
        return {'horizon': 400}

    @property
    def over(self):
        return self.step >= 2

    @property
    def success(self):
        return self.over

    def proprio(self):
        return {a: dict(joints=np.zeros(6), flange=np.eye(4), target=np.zeros(6),
                        gripper=1., grip_command=1.) for a in ARMS}

    def act(self, target):
        if self.over:
            raise AssertionError('action after termination')
        self.actions.append(target)
        self.step += 1

    def observe(self, *, depth, robot_mask):
        assert not depth and not robot_mask
        self.pictures += 1
        return dict(depth={}, robot={}, images={'head':np.zeros((1,1,3),dtype=np.uint8)})


class RoboTwinTests(unittest.TestCase):
    def setUp(self):
        self.sim = FakeSim()
        self.steps = []
        self.robot = Controller(self.sim, {}, self.steps.append)

    def test_two_grippers_stop_on_native_terminal(self):
        self.robot.act(grips=dict(left=0., right=.5))
        self.assertEqual(len(self.steps), 2)
        self.assertTrue(self.steps[-1]['success'])
        for a in self.sim.actions:
            self.assertEqual(len(a), 14)
            self.assertTrue(0 <= a[6] < a[13] < 1)

    def test_no_depth_no_privileged_queries(self):
        for op in ('depth', 'pose', 'eval_success', 'instruction', 'env'):
            with self.assertRaises(ValueError):
                self.robot.dispatch(op, [])
        self.robot.dispatch('image', ['head'])
        self.robot.capture()
        self.assertEqual(self.sim.pictures, 1)
        self.robot.act(wait=1)
        self.robot.capture()
        self.assertEqual(self.sim.pictures, 2)
        self.assertNotIn('success', self.robot.state())

    def test_preview_and_invalid_commands_never_move(self):
        self.robot.act(grips={'left':0}, preview=True)
        for invalid in ({'left':-1}, {'left':float('nan')}, {'both':.5}):
            with self.assertRaises(ValueError):
                self.robot.act(grips=invalid)
        self.assertFalse(self.sim.actions)

    def test_bimanual_paths_end_together(self):
        for n in (2, 7):
            path = np.arange(n*6).reshape(n,6)
            np.testing.assert_allclose(resample(path,10,10), path[-1])
            np.testing.assert_allclose(resample(path,5,10), np.mean(path,axis=0))
        for yaw in (0., .3, -1.2):
            rot=orientation(yaw)
            np.testing.assert_allclose(rot[:,0], [0,0,-1])
            np.testing.assert_allclose(orientation(rot),rot)
        with self.assertRaises(ValueError):
            orientation(np.diag([1.,1.,-1.]))
