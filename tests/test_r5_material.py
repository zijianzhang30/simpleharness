"""Profile selection and isolation independent of the Isaac GPU regression."""
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch,Mock

from simpleharness import r5_material as mat


class FingerPadTests(unittest.TestCase):
    def test_default_only_for_nut(self):
        with patch.dict(os.environ,{},clear=True):
            self.assertEqual(mat.profile('L3-02'),'studmax')
            for task in ('L1-03','L2-01','L2-02','L2-05','L3-01','L3-03','L3-04'):
                self.assertEqual(mat.profile(task),'stock')
                with mat.configured(task,Path('.')) as variant:
                    self.assertEqual(variant,'stock')

    def test_explicit_stock_and_invalid(self):
        with patch.dict(os.environ,R5_CONTACT_PROFILE='stock'):
            with mat.configured('L3-02', Path('.')) as name:
                self.assertEqual(name,'stock')
        with patch.dict(os.environ,R5_CONTACT_PROFILE='invalid'):
            with self.assertRaises(ValueError):
                mat.profile('L3-02')

    def test_patch_lifetime(self):
        original=Mock(return_value=['native'])
        lab=SimpleNamespace(apply_l2_finger_collisions=original)
        mocks={'robot_tasks.backends':SimpleNamespace(tuojing_lab=lab)}
        with patch.dict(os.environ,R5_CONTACT_PROFILE='grip_v1'),patch.dict(sys.modules,mocks):
            with patch.object(mat,'apply_grip') as draw:
                with self.assertRaisesRegex(RuntimeError,'end of run'):
                    with mat.configured('L3-02',Path('demo')) as name:
                        self.assertEqual(name,'grip_v1')
                        self.assertEqual(lab.apply_l2_finger_collisions('stage','robot'),['native'])
                        draw.assert_called_once_with('stage',['native'],Path('demo'))
                        raise RuntimeError('end of run')
                self.assertIs(lab.apply_l2_finger_collisions,original)

    def test_stud_never_binds_robot(self):
        original=Mock(return_value=['unchanged'])
        lab=SimpleNamespace(apply_l2_finger_collisions=original)
        with patch.dict(os.environ,{},clear=True),patch.dict(sys.modules,{'robot_tasks.backends':SimpleNamespace(tuojing_lab=lab)}):
            with patch.object(mat,'apply_stud') as stud,patch.object(mat,'apply_grip') as grip:
                with mat.configured('L3-02',Path('demo')):
                    self.assertEqual(lab.apply_l2_finger_collisions('stage','robot'),['unchanged'])
                    stud.assert_called_once_with('stage',Path('demo'))
                    grip.assert_not_called()
        data=mat.STUD_ASSET.read_text()
        self.assertIn('physxMaterial:frictionCombineMode = "max"',data)
        for key in ('Robots','physics:mass','physics:staticFriction','physics:dynamicFriction','"Nut"'):
            self.assertNotIn(key,data)

    def test_material_only(self):
        data=mat.ASSET.read_text()
        self.assertIn('physics:staticFriction = 1.2',data)
        self.assertIn('physics:dynamicFriction = 1',data)
        self.assertIn('def Material "SimpleHarnessR5GripV1"',data)
        for key in ('physics:mass','xformOp','PhysicsRigidBodyAPI','PhysicsJoint','physics:collisionEnabled'):
            self.assertNotIn(key,data)
