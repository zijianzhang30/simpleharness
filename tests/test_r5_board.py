"""Feedback and planning checks for the precision profile."""
import unittest
from types import SimpleNamespace

import numpy as np

from simpleharness.r5 import cell_source
from simpleharness.r5_bimanual import presentations, bind_precision
from simpleharness.r5_contact import Reach, forward, matrix, orient, quaternion, rotation


def observed():
    base=rotation([0.,0.,1.],-np.pi/2)
    joints={'left':np.zeros(6),'right':np.array([.46,1.82,1.88,-1.51,-.01,-1.68])}
    tcp={}
    for k,x in [('right',-.066),('left',.404)]:
        pos,r=forward(joints[k])
        tcp[k]=dict(xyz=base@pos+[x,1.56,.89],quat_wxyz=quaternion(base@r))
    return dict(tcp=tcp,joints_rad=joints)


class PreviewTests(unittest.TestCase):
    def test_search_preserves_grasp_and_clearance(self):
        state=observed()
        right=Reach(state,'right')
        left=Reach(state,'left')
        axis=np.array([.35,.08,-.93])
        axis/=np.linalg.norm(axis)
        normal=np.cross(axis,[0.,0.,1.])
        nut=right.pos+.105*axis
        robo=SimpleNamespace(state=lambda:state)
        bind_precision(robo)
        options=robo.presentations(nut,axis,normal,limit=3)
        self.assertGreater(len(options),1)
        self.assertEqual([p['cost'] for p in options],sorted(p['cost'] for p in options))
        for i,p in enumerate(options):
            self.assertIsNotNone(right.check(*p['right']))
            for name in ('pre','contact','turn'):
                self.assertIsNotNone(left.check(*p[name]))
            for earlier in options[:i]:
                self.assertGreater(np.linalg.norm(earlier['pre'][0]-p['pre'][0]),.015)
            new_r=matrix(p['right'][1])
            np.testing.assert_allclose(new_r.T@(p['nut']-p['right'][0]),right.r.T@(nut-right.pos),atol=1e-9)
            np.testing.assert_allclose(new_r.T@p['axis'],right.r.T@axis,atol=1e-9)
            np.testing.assert_allclose(matrix(p['contact'][1])[:,0],-p['axis'],atol=1e-9)
            np.testing.assert_allclose(robo.reanchor(p)['contact'][0],nut+.01*axis,atol=1e-9)

    def test_bad_observation(self):
        state=observed()
        for n in [state['tcp']['right']['xyz'],[np.nan,1.,0.],[10.,2.,1.]]:
            with self.assertRaises(ValueError):
                presentations(state,n,[1.,0.,0.],[0.,1.,0.])


class CellTests(unittest.TestCase):
    def test_explicit_delimiter(self):
        code='print(2)\n# END_CELL\n'
        self.assertEqual(cell_source(code+' unwanted'),code)
        self.assertEqual(cell_source(code+'robo.gripper("left",1)'),code)
        for text in ['print(2)\n unexpected', 's="""\n# END_CELL\n"""\nprint(s)',
                     'print(2) # END_CELL\nx=1', 'if True:\n    # END_CELL\n    pass',
                     'x=1\n# END_CELL and something\nx=2']:
            self.assertEqual(cell_source(text),text)

    def test_no_repair(self):
        code=cell_source('if True:\n# END_CELL\nprint("ignored")')
        with self.assertRaises(IndentationError):
            compile(code,'<cell>','exec')


class PushTests(unittest.TestCase):
    def test_corners_and_kinematics(self):
        from simpleharness.r5_push import push_options
        state=observed()
        center=np.array([.21,1.27])
        shift=np.array([-.015,-.008])
        for angle,turn in [(93.,20.),(123.,18.),(45.,-20.),(0.,-18.)]:
            candidates=push_options(state,center,[.216,.137],angle,.893,turn,shift)
            self.assertTrue(candidates)
            for p in candidates:
                for name in ('above','outside','start','end','exit'):
                    for arm,target in zip(('left','right'),p[name]):
                        self.assertIsNotNone(Reach(state,arm).check(*target))
                def tips(name):
                    return np.array([pos+.0176*matrix(q)[:,0] for pos,q in p[name]])
                np.testing.assert_allclose(tips('start').mean(0),np.r_[center,.893])
                np.testing.assert_allclose(tips('above')[:,2],.953)
                np.testing.assert_allclose(tips('outside')[:,:2],tips('above')[:,:2])
                np.testing.assert_allclose(tips('outside')[:,2],.893)
                np.testing.assert_allclose(np.linalg.norm(tips('start')-tips('outside'),axis=1),.018)
                np.testing.assert_allclose(tips('exit')[:,2],.953)
                end=tips('end')
                np.testing.assert_allclose(end.mean(0),np.r_[center+shift,.893])
                rot=rotation([0,0,1],np.deg2rad(turn))
                np.testing.assert_allclose((tips('start')[:,:2]-center)@rot[:2,:2].T+center+shift,end[:,:2])
                self.assertGreater(tips('start')[0,0],tips('start')[1,0])
                self.assertGreater(end[0,0],end[1,0])

    def test_no_unreachable_targets(self):
        from simpleharness.r5_push import push_options
        for bad in (0.,np.nan,-180.):
            with self.assertRaises(ValueError):
                push_options(observed(),[.2,1.2],[.2,.1],125.,.89,bad)
        self.assertEqual(push_options(observed(),[2.,1.2],[.2,.1],125.,.89,20.),[])


class ShaftTests(unittest.TestCase):
    def test_partial_cylinder(self):
        from simpleharness.r5_shaft import shaft_grasps
        x,a=np.mgrid[-.018:.018:24j,0:2:23j]
        points=np.stack([.096+x,1.14-.005*np.cos(a),.958+.005*np.sin(a)],axis=2).reshape(-1,3)
        points+=np.random.default_rng(65).normal(scale=.00006,size=points.shape)
        fit=shaft_grasps(observed(),points,[1.,0.,0.])
        np.testing.assert_allclose(fit['center'],[.096,1.14,.958],atol=.0001)
        self.assertAlmostEqual(fit['radius'],.005,delta=.0001)
        self.assertTrue(fit['options'])
        for p in fit['options']:
            self.assertGreater(p['above'][0][2],p['pinch'][0][2])
            np.testing.assert_allclose(p['lift'][0]-p['pinch'][0],[0,0,.04])
            np.testing.assert_allclose(matrix(p['pinch'][1])[:,1],[0,1,0],atol=1e-9)

    def test_degenerate_patch(self):
        from simpleharness.r5_shaft import cylinder
        for p in [np.zeros((10,3)),np.zeros((40,3)),np.arange(120).reshape(-1,3)]:
            with self.assertRaises(ValueError):
                cylinder(p,[1,0,0])
