"""Synthetic calibrated views and a public Cell round trip, without simulation."""
import unittest

import numpy as np

from experiments.audit import check_shared
from simpleharness.adapters.libero import policy
from simpleharness.adapters.libero.rgb import bind_rgb
from simpleharness.perception.compartments import check_region, compartments
from simpleharness.perception.geometry import Camera
from test_aligned import fixed_script
from test_rgb import Host


BOX = (0, 0, 193, 193)


def scene(degrees=0, *, solid=False, mirror=False):
    pose = np.diag([1., -1., -1., 1.])
    pose[:3, 3] = [.35, -.11, 1.]
    camera = Camera([[360,0,96],[0,360,96],[0,0,1]], pose, 193, 193, mirror)
    x,y = np.meshgrid(np.arange(-96,97)*.0025, np.arange(96,-97,-1)*.0025)
    c,s = np.cos(np.deg2rad(degrees)), np.sin(np.deg2rad(degrees))
    u,v = x*c+y*s, -x*s+y*c
    # Open rectangular tray with a T-shaped internal wall.
    rim = ((abs(abs(u)-.12)<.005) & (abs(v)<.155)
           | (abs(abs(v)-.15)<.005) & (abs(u)<.125)
           | (abs(u)<.005) & (abs(v)<.15)
           | (abs(v)<.005) & (u>0) & (u<.12))
    if solid:
        rim = (abs(u)<.12) & (abs(v)<.15)
    depth = np.where(rim, .9, 1.)
    centers = np.array([[-.06,0], [.06,.075], [.06,-.075]]) @ [[c,s],[-s,c]] + pose[:2,3]
    return camera, depth[:,::-1] if mirror else depth, centers


class LayoutTests(unittest.TestCase):
    def test_partial_divider_rotation_mirroring_and_sensor_noise(self):
        for degrees, mirror in [(0,False), (17,True), (43,False), (74,False), (90,True)]:
            with self.subTest(degrees=degrees):
                camera, depth, truth = scene(degrees, mirror=mirror)
                depth = depth + np.random.default_rng(11).normal(0, .0005, depth.shape)
                result = compartments(camera, depth, BOX)
                self.assertEqual(len(result['openings']), 3)
                self.assertEqual(sum(map(len,result['aligned_pairs'].values())), 1)
                for xy in truth:
                    errors = [np.linalg.norm(xy - o['center_xy_m']) for o in result['openings']]
                    self.assertLess(min(errors), .009)

    def test_no_guess_from_solid_missing_or_incomplete_view(self):
        camera, solid, _ = scene(solid=True)
        for frame in [solid, np.ones_like(solid), np.full_like(solid, np.nan), np.zeros_like(solid)]:
            self.assertEqual(compartments(camera, frame, BOX)['openings'], [])
        camera, depth, _ = scene()
        depth[:,:70] = np.nan
        result = compartments(camera, depth, BOX)
        self.assertTrue(all(o['center_xy_m'][0] > .35 for o in result['openings']))
        with self.assertRaises(ValueError):
            compartments(camera, depth, (0,-1,20,40))

    def test_point_near_boundary_or_missing(self):
        camera, depth, _ = scene()
        layout = compartments(camera, depth, BOX)
        item = layout['openings'][0]
        border = item['center_xy_m'] + np.array(layout['axes_uv'][0])*item['span_uv_m'][0]/2
        self.assertEqual(check_region(layout, 0, (*border,1.))['status'], 'near_wall')
        self.assertEqual(check_region(layout, 0, None)['status'], 'unknown')
        with self.assertRaises(ValueError):
            check_region(layout, -1, None)

    def test_cell_reuses_pre_placement_geometry_and_fresh_depth(self):
        camera, depth, _ = scene()
        kit = Host()
        kit.robo.image = lambda *a, **kw: np.zeros((*depth.shape, 3), dtype=np.uint8)
        bind_rgb(kit, dual_rgb=True, camera_reader=lambda *a:camera,
                 depth_reader=lambda name,step:depth if step==0 else np.ones_like(depth))
        kit._set_aperture = lambda goal: self.fail('unexpected gripper actuation')
        rows = []
        def reply(packet, images, deadline):
            if packet['turn']==1:
                self.assertTrue(packet['capabilities']['compartments'])
                return """
L = robo.compartments('agentview',(0,0,193,193))
assert len(L['openings']) == 3 and not memory
robo.move('arm',[.02,0,1])
"""
            if packet['turn']==2:
                return """
print(robo.check_region(L['id'],0,'wrist',L['openings'][0]['rim_pixel_rc'])['status'])
print(robo.check_region(L['id'],0,'wrist',L['openings'][1]['rim_pixel_rc'])['status'])
print(len(memory))
"""
            if packet['turn']==3:
                self.assertEqual(packet['output'], 'inside_xy\noutside_xy\n1\n')
                self.assertEqual(packet['last_region_check']['status'], 'outside_xy')
                self.assertEqual(len(packet['transitions']), 1)
            else:
                self.assertIn('check_region',packet['visual_check'])
            return 'FINISH'
        result = policy.run(kit, 'store item', reply, rows.append, control_budget=30,
                            turns=5, seconds=30, camera_source='test', spawn=fixed_script,
                            review_actions=True)
        self.assertEqual(result['step'],4)
        self.assertEqual(result['turns'],4)
        self.assertEqual(check_shared([result]), ['libero-pro'])
        with self.assertRaisesRegex(ValueError, 'mixed libero-pro'):
            check_shared([result, dict(result, layout_sha256='0'*64)])
        self.assertEqual([r['op'] for r in rows if 'op' in r],
                         ['compartments','move','check_region','check_region'])
