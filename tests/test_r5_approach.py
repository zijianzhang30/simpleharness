"""Geometric checks for angled approaches generated from visible obstacles."""
import json
from pathlib import Path
import unittest

import numpy as np

from simpleharness.r5_approach import Surface, approaches
from simpleharness.r5_clearance import hand, world
from simpleharness.r5_contact import matrix, rotation
from test_r5_board import observed


class ApproachTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1]/'simpleharness/r5_hand.json'
        cls.geometry = json.loads(path.read_bytes())
        cls.state = dict(observed(), opening={'right':.15,'left':.94})
        cls.center = np.array([.25,1.12,.996])
        x,y = np.mgrid[-.2:.5:.004,.9:1.4:.004]
        cls.plane = np.stack([x,y,np.full_like(x,.955)],-1)

    def plans(self, points, **kw):
        return approaches(self.geometry, self.state, 'left', self.center,
                          [1.,0.,0.], [0.,0.,1.], points, symmetry=6, **kw)

    def test_pivot_and_support(self):
        options = self.plans(self.plane, rise=.001)
        self.assertTrue(options)
        turn = rotation([1.,0.,0.],np.deg2rad(15))
        for p in options:
            self.assertNotEqual(p['tilt'],0)
            self.assertGreaterEqual(p['clearance_m'],.003)
            for name in ('pre','contact','turn'):
                balls = world(hand(self.geometry,'left',.94),p[name])
                self.assertGreater((balls[:,2]-balls[:,3]).min(),.955)
            r = matrix(p['contact'][1])
            np.testing.assert_allclose(p['contact'][0]+.010*r[:,0], self.center)
            np.testing.assert_allclose(p['pre'][0]+.040*r[:,0], self.center)
            self.assertAlmostEqual(r[0,1],0.)
            np.testing.assert_allclose(matrix(p['turn'][1]),turn@r,atol=1e-9)
            np.testing.assert_allclose(p['turn'][0]+.010*(turn@r)[:,0],
                                       self.center+[.001,0,0])

    def test_cover_and_blocked_poses(self):
        points = self.plane.reshape(-1,3)
        cloud = Surface(points,self.center)
        ball = np.array([[*points[10000],.005]])
        self.assertLessEqual(cloud.distance(ball),-.005)
        dense = np.concatenate([points+[0,0,d] for d in np.arange(0,.125,.02)])
        self.assertEqual(self.plans(dense),[])

    def test_input_checks(self):
        for points in ([],np.zeros((12,3)),np.zeros((30,4)),np.full((40,3),np.nan)):
            with self.assertRaises(ValueError):
                self.plans(points)
        for kw in (dict(recess=0),dict(deg=np.nan),dict(clearance=-.1),dict(limit=0)):
            with self.assertRaises(ValueError):
                self.plans(self.plane, **kw)
