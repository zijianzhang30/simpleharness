import unittest
from types import SimpleNamespace

import numpy as np

from simpleharness.calibrated_views import View, Views, fit_fixed
from simpleharness.geometry import Camera
from simpleharness.manipulation import Hand, Path, choose_route, grip_status, translate
from simpleharness.observation_adapters import dojo_camera, dojo_hands, libero_hands, r5_hands
from simpleharness.robotwin import Controller
from simpleharness.self_calibration import Landmark
from simpleharness.stereo import locate, table_height


def camera(x=0):
    return Camera([[120, 0, 64], [0, 120, 48], [0, 0, 1]],
                  [[1, 0, 0, x], [0, -1, 0, 0], [0, 0, -1, 1.2], [0, 0, 0, 1]], 128, 96)


class Perception(unittest.TestCase):
    def test_plane_depth_triangulation(self):
        cams = {'a': camera(), 'b': camera(.1)}
        target = [.05, .05, .6]
        rc = (38, 74)
        depth = np.full((96, 128), .6)
        for cue in [dict(z=.6), dict(pair=('b', (38,54))), dict(depth=depth)]:
            answer = locate({}, cams, 'a', rc, **cue)
            np.testing.assert_allclose(answer['xyz'], target, atol=1e-8)
        depth[rc] = np.nan
        self.assertIsNone(locate({}, cams, 'a', rc, depth=depth)['xyz'])
        with self.assertRaises(ValueError):
            locate({}, cams, 'a', rc, depth=depth, z=.6)
        result = locate({}, cams, 'a', rc, pair=('b',rc))
        self.assertEqual(result['reason'], 'insufficient_parallax')

    def test_patch_and_table(self):
        rng = np.random.default_rng(5)
        pattern = rng.integers(0, 255, size=(96,148,3), dtype=np.uint8)
        cams = {'a':camera(), 'b':camera(.1)}
        images = {'a':pattern[:,:128], 'b':pattern[:,20:]}
        table = table_height(images, cams, 'a', (.4,.78))
        self.assertAlmostEqual(table['z'], .6, delta=.002)
        spot = locate(images, cams, 'a', (48,64), bounds=(.4,.78))
        np.testing.assert_allclose(spot['xyz'], [0,0,.6], atol=.002)
        pattern.fill(0)
        self.assertIsNone(table_height(images, cams, 'a')['z'])
        self.assertIsNone(locate(images, cams, 'a', (48,64))['xyz'])

    def test_frame_age_and_shape(self):
        rgb = np.zeros((96,128,3), np.uint8)
        v = View(camera(), rgb, 1., 'fit')
        w = View(camera(.1), rgb, .98, 'mount')
        with self.assertRaises(ValueError):
            Views({'a':v,'b':w}, now_s=1., max_age_s=.5, max_skew_s=.01)
        with self.assertRaises(ValueError):
            Views({'a':v}, now_s=2., max_age_s=.5, max_skew_s=.01)
        with self.assertRaises(ValueError):
            View(camera(), rgb, 1., 'fit', np.zeros((96,128), np.uint16))
        views = Views({'a':v,'b':w}, now_s=1., max_age_s=.1, max_skew_s=.03)
        answer = views.pixel_to_3d('a',(38,74),pair=('b',(38,54)),bounds=(.4,.78))
        np.testing.assert_allclose(answer['xyz'], [.05,.05,.6])

    def test_single_camera_depth_table_and_ambiguity(self):
        rgb = np.zeros((96,128,3),np.uint8)
        depth = np.full((96,128),.6)
        view = View(camera(),rgb,1.,'measured',depth)
        views = Views({'fixed':view}, now_s=1.,max_age_s=.1,max_skew_s=.03)
        self.assertAlmostEqual(views.table('fixed',bounds=(.4,.8))['z'],.6)
        depth[:48] = .5
        self.assertIsNone(views.table('fixed',bounds=(.4,.8))['z'])
        depth[:] = np.nan
        self.assertIsNone(views.table('fixed',bounds=(.4,.8))['z'])

    def test_fit_checks(self):
        c = camera()
        positions = np.random.default_rng(3).uniform(-.2, .2, (30,3))
        data = [Landmark(tuple(p), c.project(p)[:2], (96,128)) for p in positions]
        got, fit = fit_fixed(data[:20], data[20:])
        np.testing.assert_allclose(got.camera_to_world, c.camera_to_world, atol=1e-6)
        self.assertLess(max(fit.check_errors_px), 1e-6)
        self.assertAlmostEqual(got.intrinsics[0,2],63.5, places=4)
        with self.assertRaises(ValueError):
            fit_fixed(data[:20], data[2:10])


class Coordination(unittest.TestCase):
    def test_relative_motion(self):
        h = {'a':Hand([-.15,0,.8],.03,True), 'b':Hand([.15,0,.8],.03,True)}
        new = translate(h, [0.,.1,.9])
        np.testing.assert_allclose(np.subtract(new['b'],new['a']), [.3,0,0])
        new = translate(h, [0.,.1,.9], [.2,0,0])
        np.testing.assert_allclose(new['a'], [-.1,.1,.9])
        self.assertEqual(grip_status(Hand([0,0,0],.01,True),.004,h['a'],.01),'gap_decreased')
        self.assertEqual(grip_status(Hand([0,0,0],.001,True),.004), 'empty_or_lost')

    def test_crossing_and_budget(self):
        def options(a, target):
            start = -1 if a == 'a' else 1
            def sample(ts):
                x = start + ts*(target-start)
                return np.stack([x, ts*0, ts*0],axis=1)[:,None,:]
            yield Path(target, 10, abs(target-start), sample)
        targets = {'a':1, 'b':-1}
        with self.assertRaises(ValueError):
            choose_route(targets, targets, options, clearance_m=.05)
        result = choose_route(targets, targets, options, clearance_m=.05,exchange=True)
        self.assertEqual(result.assignment, {'a':'b','b':'a'})
        with self.assertRaises(ValueError):
            choose_route(['a'], {'a':0},options,clearance_m=.05,budget=9)

    def test_carry_stop(self):
        if __package__:
            from .test_robotwin import FakeSim
        else:
            from test_robotwin import FakeSim
        sim = FakeSim()
        ctrl = Controller(sim, {}, lambda step: None)
        answer = ctrl.execute_paths(sim.proprio(), 0, {}, {}, {}, wait=10,
                                    stop=lambda state:'empty_or_lost')
        self.assertFalse(answer['ok'])
        self.assertEqual(answer['steps_used'],1)
        self.assertEqual(answer['stopped'],'empty_or_lost')

    def test_adapter_units(self):
        single = SimpleNamespace(eef_pos=(0,0,.5), gripper_opening=.032)
        hand = libero_hands(single, True)['arm']
        self.assertEqual(hand.gap_m, .032)
        r5 = dict(tcp={'left':{'xyz':(0,0,.5)}}, opening={'left':.4})
        self.assertAlmostEqual(r5_hands(r5, lambda a,v:v*.08)['left'].gap_m,.032)
        arm = SimpleNamespace(at=(0,0,.5),gripper=.2,goal=0)
        status = SimpleNamespace(arms={'right':arm})
        h = dojo_hands(status, lambda v,c:v*.09)['right']
        self.assertEqual(grip_status(h,.004), 'estimated_contact')
        cm = SimpleNamespace(rotation=np.eye(3), position=[0,0,1.2], width=128, height=96,
                             center_px=(64,48), focal_px=120)
        np.testing.assert_allclose(dojo_camera(cm).project([.05,.05,.6]), [38,74,.6])
