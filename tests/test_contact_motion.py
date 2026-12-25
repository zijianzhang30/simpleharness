"""Offline contact geometry and LIBERO action protocol tests."""
from types import SimpleNamespace as NS
import unittest

import numpy as np

from simpleharness.adapters.libero import policy
from simpleharness.adapters.libero.rgb import bind_rgb
from simpleharness.manipulation import contact
from simpleharness.perception.geometry import Camera
from simpleharness.perception.panel import panel
from test_aligned import fixed_script
from test_rgb import Host


class ContactGeometry(unittest.TestCase):
    def test_arc_sign_and_radial_error(self):
        for sign in (1, -1):
            points = np.array([[.15,0,1]] + contact.swing([.15,0,1], [0,0], sign*90))
            np.testing.assert_allclose(points[-1], [0,sign*.15,1], atol=1e-10)
            midpoints = (points[:-1] + points[1:]) / 2
            self.assertGreaterEqual(np.linalg.norm(midpoints[:,:2],axis=1).min(), .148)
            self.assertTrue(np.all(points[:,2]==1))

    def test_invalid_paths(self):
        for delta in ([np.nan,0,0], [0,0,0], [0,.21,0]):
            with self.assertRaises(ValueError):
                contact.slide([0,0,1],delta)
        for center, degrees in (([0,0], 10), ([0,.4], 90), ([0,.15], 125), ([np.inf,0],10)):
            with self.assertRaises(ValueError):
                contact.swing([0,0,1],center,degrees)

    def test_reverse_only_after_measurable_straight_travel(self):
        for end in ([.001,0,1], [.053,.02,1], [-.02,0,1]):
            self.assertIsNone(contact.progress([0,0,1],end,[.1,0,1])['retreat_xyz'])
        r = contact.progress([0,0,1],[.053,0,1],[.1,0,1])
        self.assertEqual(r['advance_m'], .053)
        np.testing.assert_allclose(r['retreat_xyz'], [.023,0,1])

    def test_upright_face_only(self):
        K = np.array([[250,0,40],[0,250,30],[0,0,1]])
        pose = np.eye(4)
        pose[:3,:3] = [[0,0,1],[1,0,0],[0,1,0]]
        cam = Camera(K,pose,80,60)
        depth = np.ones((60,80))
        box = (1,1,58,78)
        face = panel(cam,depth,box)
        np.testing.assert_allclose(face['normal_xy'], [-1,0])
        self.assertEqual(face['center_xy_m'][0],1)
        for c,d in ((cam, depth*0),(Camera(K,np.eye(4),80,60),depth)):
            self.assertEqual(panel(c,d,box)['status'], 'insufficient_evidence')

    def test_oblique_panel_with_short_adjacent_but_long_central_baselines(self):
        # One row covers 30 mm of height, two span more than the edge guard.
        cam = Camera([[250,0,40],[0,33,3],[0,0,1]],
                     [[0,0,1,0],[1,0,0,0],[0,1,0,0],[0,0,0,1]],80,7)
        box = (0,0,7,80)
        depth = np.ones((7,80))
        face = panel(cam,depth,box)
        self.assertEqual(face['status'],'candidate')
        np.testing.assert_allclose(face['normal_xy'],[-1,0])
        # No contiguous vertical support across gaps or a row of isolated pixels.
        for bad in (np.where(np.indices(depth.shape)[0]%2,1.,1.2),
                    np.where(np.indices(depth.shape)[0]%2,1.,np.nan)):
            self.assertEqual(panel(cam,bad,box)['status'],'insufficient_evidence')


def fixture():
    kit = Host()
    bind_rgb(kit, dual_rgb=True, control_steps=kit.robo._backend.env_steps,
             depth_reader=lambda name,step: np.ones((9,12)),
             camera_reader=lambda name,step: Camera(np.eye(3),np.eye(4),12,9))
    kit._set_aperture = lambda goal: None
    kit._contact_preview = lambda path,speed: dict(ok=True,planned_steps=4)
    def drive(pose,via,speed):
        kit.robo.ticks += 4
        kit.robo.step += 1
        if kit.robo.step == 1:
            kit.robo.pos[0] += .053
            return NS(status='stalled',ok=False,error_m=.047)
        kit.robo.pos[:] = pose
        return NS(status='reached',ok=True,error_m=0)
    kit._globals['robo'].move = drive
    return kit


class ContactProtocol(unittest.TestCase):
    def test_preview_does_not_act_and_recovery_needs_new_view(self):
        kit = fixture()
        def reply(packet,images,deadline):
            if packet['turn']==1:
                return """p=robo.slide([.1,0,0],preview=True)
assert p.ok and not memory and robo.state()['step']==0
print(robo.slide([.1,0,0]))
robo.retreat()"""
            if packet['turn']==2:
                self.assertIn('paused',packet['output'])
                self.assertEqual(packet['recovery']['advance_m'],.053)
                self.assertEqual(packet['state']['step'],4)
                return """assert robo.retreat(preview=True).ok and len(memory)==1
print(robo.retreat())"""
            self.assertNotIn('recovery',packet)
            self.assertEqual(packet['state']['step'],8)
            return 'FINISH'
        policy.run(kit,'test',reply,lambda row: None,control_budget=30,
                   turns=4,seconds=30,camera_source='test',spawn=fixed_script,
                   review_actions=True,contact_motion=True)
        np.testing.assert_allclose(kit.robo.pos,[.023,0,1])
        self.assertEqual(kit.robo.opening,.08)

    def test_rejected_plan_never_executes(self):
        kit = fixture()
        kit._contact_preview = lambda path,speed: dict(ok=False,status='over_budget')
        ctrl = policy.Panda(kit,2,review_actions=True,contact_motion=True)
        with self.assertRaisesRegex(ValueError,'over_budget'):
            ctrl.dispatch('move',['arm',[.1,0,0],None,'slide',.6])
        self.assertEqual(ctrl.step,0)
