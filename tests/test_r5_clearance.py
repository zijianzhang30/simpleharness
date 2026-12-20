"""Independent endpoint, symmetry and API checks on the R5a hand model."""
from pathlib import Path
from types import SimpleNamespace
import json
import unittest

import numpy as np
from simpleharness.r5_clearance import (bind_clearance, hand, world, separation,
                                       clear_grasps, screen, measured)
from simpleharness.r5_contact import orient, matrix, Reach
from test_r5_board import observed


class ClearanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.g = json.loads((Path(__file__).resolve().parents[1]/'simpleharness/r5_hand.json').read_bytes())

    def setUp(self):
        self.s = dict(observed(),opening={'right':.15,'left':.91})
        self.robo = SimpleNamespace(state=lambda:self.s)
        bind_clearance(self.robo,self.g)

    def test_ball_and_box_at_corner(self):
        fixed = np.array([[0.,0.,0.,.01]])
        moving = np.array([[.013,.014,0.,.002]])
        self.assertAlmostEqual(separation(moving,fixed),.003)
        moving[0,0:2] = [.011,.01]
        self.assertAlmostEqual(separation(moving,fixed),-.001)
        moving[0,:3] = 0.
        self.assertLess(separation(moving,fixed),0.)

    def test_opening_controls_fingers_only(self):
        closed = hand(self.g,'left',0.)
        gap = hand(self.g,'left',1.)
        delta = gap - closed
        self.assertAlmostEqual(delta[:,1].max(),.035)
        self.assertAlmostEqual(delta[:,1].min(),-.035)
        np.testing.assert_allclose(delta[:,[0,2,3]],0.)
        self.assertTrue(np.all(closed[:,3]>0))
        self.assertLess(len(closed),len(hand(self.g,'right',0.)))
        with self.assertRaises(ValueError):
            hand(self.g,'third',0.)
        with self.assertRaises(ValueError):
            hand(self.g,'right',float('nan'))

    def test_foreign_pose_and_own_pose(self):
        for arm,other in [('left','right'),('right','left')]:
            p,q = measured(self.s,other)
            self.assertLess(self.robo.clearance(arm,p,q),0.)
            self.assertGreater(self.robo.clearance(arm,p+[.8,0,0],q),.3)

    def test_axis_sign_controls_free_end(self):
        x,a=np.mgrid[-.018:.018:24j,0:2:23j]
        pts=np.stack([.096+x,1.14-.005*np.cos(a),.958+.005*np.sin(a)],axis=2).reshape(-1,3)
        for sign in (-1,1):
            result=clear_grasps(self.g,self.s,pts,[sign,0,0])
            self.assertTrue(result['options'])
            self.assertLess(result['mount_extent_m'][0],0.)
            self.assertGreater(result['mount_extent_m'][-1],.1)
            q=result['options'][0]['pinch'][1]
            self.assertLess(matrix(q)[0,2]*sign,-.8)
            for item in result['options']:
                for pose in item.values():
                    self.assertIsNotNone(Reach(self.s,'right').check(*pose))

    def test_clearance_screen_checks_all_stages(self):
        loc=measured(self.s,'right')
        distant=(loc[0]+[.65,0.,0.],loc[1])
        goal=dict.fromkeys(('pre','contact','turn'),distant)
        self.assertEqual(len(screen(self.g,self.s,'left',[goal])),1)
        for key in goal:
            self.assertFalse(screen(self.g,self.s,'left',[dict(goal,**{key:loc})]))
        self.assertFalse(screen(self.g,self.s,'left',[dict(goal,right=distant)],paired=True))

    def test_original_geometry_unchanged(self):
        balls=hand(self.g,'right',.12)
        copy=balls.copy()
        shifted=world(balls,([1.,0.,0.],orient([0,0,-1],[0,1,0])))
        np.testing.assert_array_equal(balls,copy)
        np.testing.assert_array_equal(shifted[:,3],copy[:,3])
