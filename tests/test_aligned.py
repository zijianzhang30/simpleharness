"""Deterministic public observations, no simulator, GPU, policy or network."""
import sys
import subprocess
import unittest
from types import SimpleNamespace

import numpy as np

from simpleharness.aligned import Controller
from simpleharness.aligned_motion import Plan, joint_observation, target_rotation
from simpleharness.aligned_vision import Vision
from simpleharness.geometry import Camera
from simpleharness.x5 import ARMS
from simpleharness.x5_motion import JointPlan
from tools.aligned.episode import run
from tools.aligned.robotwin import TwinSource


def camera():
    return Camera([[300,0,159.5],[0,300,119.5],[0,0,1]],np.diag([1.,-1.,-1.,1.])+
                  np.eye(4,k=1)*[0,0,0,1.],320,240)


class Source:
    def __init__(self,gap=.03,limit=20):
        self.env = SimpleNamespace(step_lim=limit)
        self.step = 0
        self.gaps = dict.fromkeys(ARMS,gap)
        self.commands = dict.fromkeys(ARMS,0.)
        self.joints = {a:np.array([x,0,.8,0,0,0]) for a,x in zip(ARMS,(-.2,.2))}
        self.hook = lambda:None

    @property
    def over(self):
        return self.step == self.env.step_lim

    def _send(self,plan,i):
        self.step += 1
        for a in ARMS:
            self.commands[a] = plan.commands[a][i]
            self.joints[a] = plan.joints[a][i].copy()
        self.hook()

    def _read(self):
        if self.over:
            raise AssertionError('Read after terminal action')
        return (self.joints,self.commands,self.gaps,{'head':np.zeros((240,320,3),np.uint8)},
                {'head':camera()})


class Stub:
    def __init__(self):
        self.chains = dict.fromkeys(ARMS,self)

    def grasp_pose(self,q):
        t = np.eye(4)
        t[:3,3] = q[:3]
        return t

    def plan(self,arms,poses,grips,budget,**kw):
        q,cmd,goals = {},{},{}
        n = 3 if (poses or grips) else 1
        for a in ARMS:
            p,r = poses.get(a,(arms[a]['xyz'],None))
            q[a] = np.linspace(arms[a]['q'],np.r_[p,0,0,0],n+1)[1:]
            cmd[a] = np.repeat(grips.get(a,arms[a]['command']),n)
            if a in poses:
                goals[a] = (p,target_rotation(r,arms[a]['R']))
        return Plan(JointPlan(q,cmd,.2),goals,dict(zip(ARMS,ARMS)),n)


def fixed_script(script):
    # Only used with the literal test below. Production uses the networkless worker.
    return subprocess.Popen([sys.executable,'-IBu','-c',script],stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE,bufsize=0)


class Alignment(unittest.TestCase):
    def test_worker_contract(self):
        src = Source()
        calls = []
        def reply(packet,images,deadline):
            self.assertEqual(packet['instruction'],'fixed test')
            if packet['turn'] == 1:
                self.assertIn('robo.approaches',packet['api'])
                return """
s = robo.pair()
assert np.allclose(s.relative()[0],[-.4,0,0])
l,r = s.coupled('left',([-.2,0,.9],None))
assert np.allclose(r[0],[.2,0,.9]) and s.check(l,r).passed
assert np.allclose(s.arc([0,0,0],[0,0,1],90)[0][0],[0,-.2,.8])
assert robo.observe().rgb.shape == (240,320,3)
assert np.allclose(robo.locate('head',[119.5,159.5],z=.8)['xyz'],[0,0,.8])
assert robo.carry([0,0,.9]).steps==3 and robo.state()['step']==0
assert robo.carry([0,0,.9],preview=False).ok and len(memory)==1
try:
    s.check(l,r)
except ValueError:
    print('stale')
"""
            self.assertEqual(packet['output'],'stale\n')
            self.assertEqual(packet['state']['step'],3)
            self.assertNotIn('success',packet['state'])
            return 'FINISH'
        row = run(src,'robodojo','fixed test',reply,calls.append,backend=Stub(),spawn=fixed_script)
        self.assertEqual(row['reason'],'finish')
        self.assertFalse(row['skill'] or row['depth'])
        self.assertEqual([c['op'] for c in calls],['act','locate','carry','carry'])

    def test_unknown_requires_per_move_support(self):
        src = Source(None)
        ctrl = Controller(src,'robodojo',Stub())
        self.assertEqual(ctrl.state()['grip']['left'],'unknown')
        args = [[0,0,.84],None,False,False]
        with self.assertRaisesRegex(ValueError,'unknown'):
            ctrl.dispatch('carry',args)
        self.assertEqual(src.step,0)
        self.assertTrue(ctrl.dispatch('carry',args[:2]+[True,False])['ok'])
        with self.assertRaises(ValueError):
            ctrl.dispatch('release',['left',False,False])
        self.assertEqual(src.step,3)

    def test_no_release_on_empty_support(self):
        src = Source(.001)
        ctrl = Controller(src,'robodojo',Stub())
        with self.assertRaisesRegex(ValueError,'empty_or_lost'):
            ctrl.dispatch('release',['right',True,False])
        self.assertEqual(src.step,0)

    def test_contact_loss_stops(self):
        for gap,reason in [(.012,'gap_decreased'),(.001,'empty_or_lost')]:
            src = Source()
            src.hook = lambda:src.gaps.update(left=gap)
            ctrl = Controller(src,'robodojo',Stub())
            row = ctrl.dispatch('carry',[[0,0,.9],None,False,False])
            self.assertEqual(row['stopped'],'left_'+reason)
            self.assertEqual(row['state']['last_event']['step'],1)
            self.assertEqual(src.step,1)

    def test_relative_drift(self):
        src = Source()
        src.hook = lambda:src.joints['right'].__setitem__(0,.23)
        ctrl = Controller(src,'robodojo',Stub())
        row = ctrl.dispatch('carry',[[0,0,.9],None,False,False])
        self.assertEqual(row['stopped'],'relative_pose_drift')
        self.assertEqual(src.step,1)

    def test_gap_drop_blocks_release_and_raw_opens_until_regrasp(self):
        src = Source()
        src.hook = lambda:src.gaps.update(left=.012)
        ctrl = Controller(src,'robotwin',Stub())
        row = ctrl.dispatch('carry',[[0,0,.9],None,False,False])
        self.assertEqual(row['stopped'],'left_gap_decreased')
        ctrl.dispatch('act',[None,None,False,False,1])
        self.assertEqual(ctrl.state()['grip']['left'],'gap_decreased')
        for op,args in [('release',['right',True,False]),
                        ('act',[None,dict(right=1.),False,False,0]),
                        ('carry',[[0,0,.87],None,True,False])]:
            with self.assertRaises(ValueError):
                ctrl.dispatch(op,args)
        self.assertEqual(src.step,2)
        self.assertEqual(src.commands['right'],0.)
        src.hook = lambda:src.gaps.update(left=.07 if src.commands['left']>.5 else .03)
        ctrl.dispatch('act',[None,dict(left=1.),False,False,0])
        with self.assertRaises(ValueError):
            ctrl.dispatch('act',[None,dict(right=1.),False,False,0])
        ctrl.dispatch('act',[None,dict(left=0.),False,False,0])
        self.assertTrue(ctrl.dispatch('release',['right',False,False])['ok'])

    def test_joint_lag_stops(self):
        src = Source()
        src.hook = lambda:src.joints['right'].__setitem__(4,.4)
        ctrl = Controller(src,'robodojo',Stub())
        row = ctrl.dispatch('act',[None,None,False,False,5])
        self.assertEqual(row['stopped'],'joint_tracking_error')
        self.assertEqual(row['peak_joint_error_rad'],.4)
        self.assertEqual(src.step,2)

    def test_turn_measured_radial_stop(self):
        src = Source()
        src.hook = lambda:src.joints['left'].__setitem__(0,-.21)
        ctrl = Controller(src,'robodojo',Stub())
        plan = ctrl.motion.plan(ctrl.arms,{'left':([-.2,0,.81],None)},{},20)
        row = ctrl.execute(plan,False,required=['left'],
                           axis_guard=('left',np.array([-.2,0,.8]),[0,0,1],.004))
        self.assertEqual(row['stopped'],'turn_axis_drift')
        self.assertAlmostEqual(row['measured_radial_m'],.01)
        self.assertEqual(src.step,1)

    def test_wait_budget_and_terminal(self):
        src = Source(limit=3)
        ctrl = Controller(src,'robodojo',Stub())
        for n in (4,-1,2.5,61):
            with self.assertRaises(ValueError):
                ctrl.dispatch('act',[None,None,False,False,n])
        self.assertEqual(src.step,0)
        self.assertTrue(ctrl.dispatch('act',[None,None,False,False,3])['ended'])
        self.assertEqual(src.step,3)

    def test_observed_joint_not_clipped(self):
        self.assertEqual(joint_observation([0]*5+[3.15])[-1],3.15)
        for v in ([0]*5,[0]*5+[np.nan]):
            with self.assertRaises(ValueError):
                joint_observation(v)

    def test_twin_rgb_and_gap(self):
        class Sim:
            over,step = False,0
            def status(self):
                return dict(horizon=100)
            def proprio(self):
                return {a:dict(gripper=.5,grip_command=0.,joints=np.zeros(6)) for a in ARMS}
            def observe(self,depth,robot_mask):
                return dict(images={},cameras={},depth=depth,robot=robot_mask)
        source = TwinSource(Sim(),None)
        ctrl = Controller(source,'robotwin',Stub())
        self.assertAlmostEqual(ctrl.state()['left']['gap'],.035)
        self.assertEqual(ctrl.state()['grip']['left'],'possible_contact')


class VisionChecks(unittest.TestCase):
    def test_fixed_camera_independent(self):
        v = Vision('factory')
        v.update(0,dict(head=np.zeros((240,320,3))),{})
        train = np.random.default_rng(6).uniform(-.15,.15,size=(18,3))
        pts = np.vstack([train,np.eye(3)*.12,-np.eye(3)*.12])
        for i,p in enumerate(pts):
            v.landmark(p,camera().project(p)[:2],i>=18)
        with self.assertRaises(ValueError):
            v.landmark(pts[0],(0,0),True)
        self.assertLess(max(v.fit_head()['check_errors_px']),1e-5)
        np.testing.assert_allclose(v.fixed.intrinsics,camera().intrinsics,atol=1e-5)

    def test_insufficient_coverage_rejected(self):
        v = Vision('factory')
        v.update(0,dict(head=np.zeros((240,320,3))),{})
        for i,p in enumerate(np.random.default_rng(6).uniform(-.15,.15,size=(24,3))):
            v.landmark(p,camera().project(p)[:2],i>=18)
        with self.assertRaisesRegex(ValueError,'coverage'):
            v.fit_head()
        self.assertIsNone(v.fixed)
        self.assertEqual(v.source,'factory')

    def test_texture_and_loss(self):
        v = Vision('factory')
        frame = np.random.default_rng(3).integers(0,255,(240,320,3),dtype=np.uint8)
        for i,img in enumerate([frame,np.roll(frame,7,axis=0),np.zeros_like(frame)]):
            v.update(i,dict(head=img),dict(head=camera()))
            out = v.track('mark',(60,100) if i==0 else None,.2)
            if i<2:
                np.testing.assert_array_equal(out['pixel'],[60+7*i,100])
            else:
                self.assertIsNone(out['pixel'])
        with self.assertRaises(ValueError):
            v.track('mark')

    def test_region_wrap_and_occlusion(self):
        v = Vision('factory')
        x = np.linspace(-.08,.08,160)
        points = np.concatenate([np.column_stack((x,np.full_like(x,y))) for y in (-.04,.04)]
                                +[np.column_stack((np.full_like(x,y),x/2)) for y in (-.08,.08)])
        for i,deg in enumerate((0,30,60,90,120,None,150)):
            v.update(i,{},dict(head=camera()))
            c,s = np.cos(np.deg2rad(deg or 0)),np.sin(np.deg2rad(deg or 0))
            rc = [] if deg is None else (points @ np.array([[c,s],[-s,c]]) * [300,-300])[:,::-1]+[119.5,159.5]
            out = v.region('part',rc,0.)
            if deg is None:
                self.assertIsNone(out['net_deg'])
            else:
                self.assertAlmostEqual(out['net_deg'],deg if i<5 else 0,delta=1.)
            with self.assertRaises(ValueError):
                v.region('part',rc,0.)
