import unittest
from simpleharness.r5_rejections import RejectionHistory, describe


class RejectionTests(unittest.TestCase):
    def setUp(self):
        self.h = RejectionHistory()
        self.t = dict(status='rejected', steps_used=0, command_s=1.25,
                      message='planner [goal_ik_not_found]')

    def call(self, x=0., arm='left', **kwargs):
        return self.h.observe('move',[arm,[x,0.,0.],None],{**self.t, **kwargs})

    def test_same_arm_and_local_targets_only(self):
        self.assertIsNone(self.call())
        self.assertIsNone(self.call(.10))
        self.assertIsNone(self.call(.003,'right'))
        self.assertIsNone(self.call(.018))
        self.assertIsNone(self.call(.01,message='[start_collision]'))
        group=self.call(.01)
        self.assertEqual(group,dict(arm='left',attempts=3,command_s=3.75,farthest_mm=10.))
        self.assertIn('3 rejected left',describe(group))

    def test_resets_after_movement_of_either_hand(self):
        for status in ['action_timeout','completed']:
            self.call()
            self.call()
            self.assertIsNone(self.call(arm='right',status=status,steps_used=1))
            self.assertIsNone(self.call())
        self.h.observe('gripper',['right',1],dict(self.t,status='completed'))
        self.assertFalse(self.h.attempts)

    def test_bad_point_does_not_replace_native_response(self):
        self.assertIsNone(self.call(float('nan')))
        self.assertIsNone(self.call('bad'))
        self.assertFalse(self.h.attempts)
