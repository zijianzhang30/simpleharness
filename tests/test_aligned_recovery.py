"""CPU-only recovery checks with synthetic RGB frames and joint echo."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from simpleharness.aligned import Controller
from simpleharness.aligned_motion import HexaMotion
from simpleharness.manipulation import Path, RouteError, choose_route
from tools.aligned.episode import run
from test_aligned import Source, Stub, fixed_script


class Staging(HexaMotion):
    def __init__(self):
        self.stub = Stub()
        self.chains = self.stub.chains
        self.stub.rig = SimpleNamespace(bases={'left':([0,0,0],0)})
        self.reason = 'fingertips_table'

    def plan(self, arms, poses, grips, budget, **kw):
        if poses:
            p,r = poses['left']
            if (self.reason=='fingertips_table' and p[2] < .803 or
                    self.reason=='ik' and r is None or self.reason=='path' and
                    p[0]==-.2 and arms['left']['xyz'][0]==-.2):
                raise RouteError('no_path',self.reason,{'left':{self.reason}})
        return self.stub.plan(arms,poses,grips,budget,**kw)


class Planning(unittest.TestCase):
    def setUp(self):
        self.src = Source()
        self.src.commands.update(left=1.,right=1.)
        self.motion = Staging()
        self.ctrl = Controller(self.src,'robodojo',self.motion)
        self.poses = {'left':([-.2,0,.8],None)}

    def test_explicit_preview_and_rejection_do_not_move(self):
        row = self.ctrl.dispatch('suggest',[self.poses,True])
        alt = row['candidate']
        self.assertEqual((alt['kind'],alt['raise_mm'],alt['linear']),('raise',3,True))
        self.assertNotIn('suggestion',self.ctrl.state())
        with self.assertRaises(RouteError):
            self.ctrl.dispatch('act',[self.poses,None,True,True,0])
        self.assertNotIn('suggestion',self.ctrl.state())
        with self.assertRaisesRegex(ValueError,'Inspect raise'):
            self.ctrl.dispatch('act',[self.poses,None,True,False,0])
        self.assertEqual(self.src.step,0)
        self.assertEqual(self.poses['left'][0][2],.8)
        selected = self.ctrl.state()['suggestion']['poses']
        self.assertTrue(self.ctrl.dispatch('act',[selected,None,True,False,0])['ok'])
        self.assertNotIn('suggestion',self.ctrl.state())

    def test_no_adjustment_while_loaded_or_closing(self):
        with self.assertRaises(RouteError):
            self.ctrl.dispatch('act',[self.poses,dict(left=0.),False,False,0])
        self.assertNotIn('suggestion',self.ctrl.state())
        self.ctrl.arms['left']['command'] = 0.
        self.assertIsNone(self.ctrl.dispatch('suggest',[self.poses,False])['candidate'])
        self.assertEqual(self.src.step,0)

    def test_tilt_only_failed_side(self):
        self.motion.reason = 'ik'
        targets = dict(self.poses,right=([.21,0,.8],None))
        alt = self.ctrl.dispatch('suggest',[targets,True])['candidate']
        self.assertEqual(alt['kind'],'tilt')
        self.assertTrue(alt['linear'])
        np.testing.assert_allclose(alt['poses']['right'][1],np.eye(3))
        np.testing.assert_allclose(alt['poses']['left'][0],[-.2,0,.8])

    def test_waypoint_preserves_contact_and_respects_linear(self):
        self.motion.reason = 'path'
        self.assertIsNone(self.ctrl.dispatch('suggest',[self.poses,True])['candidate'])
        alt = self.ctrl.dispatch('suggest',[self.poses,False])['candidate']
        self.assertEqual(alt['kind'],'waypoint')
        np.testing.assert_allclose(alt['contact']['left'][0],[-.2,0,.8])
        self.assertEqual(self.src.step,0)

    def test_route_reasons(self):
        def preview(*args):
            yield Path(None,4,0,lambda ts:np.zeros((len(ts),1,3)))
        for budget,reason in [(3,'budget'),(4,'clearance')]:
            with self.assertRaises(RouteError) as ctx:
                choose_route('ab',{'a':None,'b':None},preview,clearance_m=.075,budget=budget)
            self.assertEqual(ctx.exception.reason,reason)

    def test_retry_exact_before_rejecting(self):
        motion = HexaMotion.__new__(HexaMotion)
        motion.chains = {'left':SimpleNamespace(low=-np.ones(6),high=np.ones(6),clip=lambda q:q)}
        motion.speed = object()
        motion.ik = ik = Mock()
        miss = SimpleNamespace(clear=True,reached=False)
        ok = SimpleNamespace(clear=True,reached=True,q=np.ones(6)*.01)
        ik.solve.return_value = miss,[miss]
        ik.refine.return_value = ok
        ik.line_path.return_value = object(),''
        ik.actions_for.return_value = [ok.q]
        pose = ([-.2,.1,.8],np.eye(3))
        path,reason = motion._path('left',np.zeros(6),pose,True,True)
        self.assertIsNone(reason)
        np.testing.assert_allclose(path[-1],ok.q)
        np.testing.assert_equal(ik.solve.call_args.args[1],ik.refine.call_args.args[1])

    def test_cell_api(self):
        def reply(packet,*_):
            if packet['turn']==1:
                return """
p = {'left':([-.2,0,.8],None)}
assert robo.watch('left',None)['status']=='off'
assert robo.suggest(p)['candidate']['raise_mm']==3
try:
    robo.act(p)
except ValueError:
    print(robo.state()['suggestion']['kind'], len(memory))
"""
            self.assertEqual(packet['output'],'raise 0\n')
            self.assertFalse(packet['transitions'])
            return 'FINISH'
        run(self.src,'robodojo','offline',reply,lambda _:None,backend=self.motion,spawn=fixed_script)


class Texture(Source):
    def __init__(self):
        super().__init__(None)
        self.image = np.random.default_rng(7).integers(0,255,(240,320,3),dtype=np.uint8)
        self.shift = 0

    def _read(self):
        *data,images,cameras = super()._read()
        images['head'] = np.roll(self.image,self.shift*self.step,axis=1)
        return (*data,images,cameras)


class VisualFeedback(unittest.TestCase):
    def setUp(self):
        self.src = Texture()
        self.ctrl = Controller(self.src,'robodojo',Stub())
        self.ctrl.dispatch('watch',['left',[110,100],0.,None])

    def move(self, dx=.05):
        return self.ctrl.dispatch('act',[{'left':([-.2+dx,0,.8],None)},None,False,False,0])

    def test_co_motion_is_only_evidence(self):
        self.src.shift = 5
        result = self.move()
        self.assertTrue(result['ok'])
        self.assertEqual(result['state']['load_motion']['left']['status'],'consistent')
        self.assertEqual(result['grip']['left'],'unknown')
        with self.assertRaisesRegex(ValueError,'unknown'):
            self.ctrl.dispatch('carry',[[0,0,.9],None,False,False])

    def test_inconsistent_motion(self):
        row = self.move()
        self.assertEqual(row['stopped'],'visual_motion_mismatch')
        self.assertFalse(row['ok'])
        self.assertFalse(self.ctrl.vision.watches)
        self.assertEqual(row['state']['load_motion']['left']['status'],'inconsistent')

    def test_seed_from_two_cameras_and_abstain_on_parallel_rays(self):
        vision = self.ctrl.vision
        cam = vision.cameras['head']
        pose = cam.camera_to_world.copy()
        pose[0,3] += .1
        vision.cameras['wrist'] = type(cam)(cam.intrinsics,pose,cam.width,cam.height)
        def seed(col):
            return self.ctrl.dispatch('watch',['left',[110,100],None,['wrist',[110,col]]])
        self.assertEqual(seed(70)['method'],'triangulation')
        self.assertEqual(seed(100)['reason'],'insufficient_parallax')
        self.assertFalse(vision.watches)

    def test_untextured_seed_rejected(self):
        self.ctrl.vision.images['head'].fill(0)
        with self.assertRaisesRegex(ValueError,'texture'):
            self.ctrl.dispatch('watch',['left',[110,100],0.,None])
        self.assertFalse(self.ctrl.vision.watches)

    def test_weak_motion_occlusion_and_opening(self):
        self.assertEqual(self.move(.001)['state']['load_motion']['left']['status'],'unknown')
        self.src.image.fill(0)
        self.assertEqual(self.move()['state']['load_motion']['left']['reason'],'ambiguous_or_lost')
        self.assertFalse(self.ctrl.vision.watches)
        self.src.image = Texture().image
        self.ctrl.dispatch('act',[None,None,False,False,1])
        self.ctrl.dispatch('watch',['left',[110,100],0.,None])
        self.ctrl.dispatch('act',[None,{'left':1.},False,False,0])
        self.assertFalse(self.ctrl.vision.watches)
        self.assertNotIn('load_motion',self.ctrl.state())
