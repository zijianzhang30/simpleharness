from types import SimpleNamespace
import unittest
from unittest.mock import Mock
import numpy as np
from simpleharness.r5_pinch import bind_pinch,window


class PinchTests(unittest.TestCase):
    def setUp(self):
        self.robot = SimpleNamespace(state=Mock(),gripper=Mock())
        bind_pinch(self.robot)

    def test_width_budget(self):
        self.assertAlmostEqual(window(.020,.014)['opening'],15/70)
        self.assertAlmostEqual(window(.032,.018,.001,.002)['gap_m'],.024)
        for bad in [-.0004,np.nan,np.inf]:
            with self.assertRaises(ValueError):
                window(.03,.015,bad)

    def test_preview_or_invalid(self):
        self.assertTrue(self.robot.pinch('left',.04,.02)['passed'])
        for width,avoid,offset in [(.071,.02,0),(.016,.014,.001),(.01,.02,0)]:
            self.assertFalse(self.robot.pinch('left',width,avoid,offset,execute=True)['passed'])
        self.robot.state.assert_not_called()
        self.robot.gripper.assert_not_called()

    def test_no_unintended_open(self):
        self.robot.state.return_value = {'opening':{'right':.1}}
        r = self.robot.pinch('right',.035,.015,execute=True)
        self.assertFalse(r['passed'])
        self.robot.gripper.assert_not_called()

    def test_uses_native_gap_and_receipt(self):
        self.robot.state.side_effect = [{'opening':{'left':v}} for v in (.8,.4)]
        self.robot.gripper.return_value = SimpleNamespace(status='completed')
        result = self.robot.pinch('left',.030,.018,execute=True)
        self.robot.gripper.assert_called_once_with('left',.019/.070)
        self.assertAlmostEqual(result['measured_gap_m'],.028)
        self.assertEqual(result['status'],'completed')
