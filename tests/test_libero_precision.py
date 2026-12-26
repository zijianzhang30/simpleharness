"""Tests for the opt-in LIBERO-Pro motion and paired feedback protocol."""
import json
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

from simpleharness.adapters.libero import policy, precision
from simpleharness.manipulation import so3
from simpleharness.manipulation.planning import PlanRejected
from test_aligned import fixed_script
from test_contact_motion import fixture


class PrecisionMotion(unittest.TestCase):
    def setUp(self):
        self.kit = fixture()
        self.ctrl = policy.Panda(self.kit,50,review_actions=True,contact_motion=True,
                                 precision_motion=True)

    def test_marked_region_rejects_preview_and_execution_before_dispatch(self):
        obstacles = np.array([[.14+x, y, .925] for x in np.arange(-.022,.023,.009)
                              for y in np.arange(-.018,.019,.009)])
        self.kit._measure = lambda *a, **kw: NS(points=obstacles, size=(.05,.05,.01),
                                               center=(.14,0,.925))
        ctrl = policy.Panda(self.kit,50,review_actions=True,contact_motion=True,
                            precision_motion=True,protect_placements=True)
        placement = ctrl.dispatch('protect',['agentview',[1,2,5,7],[.91,.95]])
        self.assertEqual(placement['status'], 'protected')
        attempt = ['arm',[.23,0,1.],None,'xyz',1.,[]]
        for operation in ('preview','move'):
            result = ctrl.dispatch(operation,attempt)
            self.assertFalse(result['ok'])
            self.assertEqual(result['status'],'protected_region')
            self.assertEqual(result['region_id'],placement['id'])
            self.assertGreater(result['first_fraction'],0)
        self.assertEqual(ctrl.step,0)
        self.assertFalse(ctrl.paired.history)
        higher = ['arm',[.23,0,1.20],None,'xyz',1.,[]]
        self.assertTrue(ctrl.dispatch('preview',higher)['ok'])
        ctrl.dispatch('unprotect',[placement['id']])
        self.assertTrue(ctrl.dispatch('preview',attempt)['ok'])

    def test_carry_preview_uses_current_grasp_and_releases_cache(self):
        views = (['closed'], ['lifted'])
        self.kit._carry_views = lambda grasp, current: views
        ctrl = policy.Panda(self.kit, 50, review_actions=True, contact_motion=True,
                            precision_motion=True)
        carry = ctrl.carry_preview
        args = ['arm', [.2, 0, 1.06], None, 'xyz', 1., []]
        self.assertNotIn('carry', ctrl.dispatch('preview', args))
        close = NS(steps=3, action='gripper', holding=True)
        anchor = ctrl.current
        carry.after_action(close, anchor, None, True)
        self.assertNotIn('carry', ctrl.dispatch('preview', args))
        self.kit.robo.step = 1
        self.kit.robo.pos[2] += .06
        ctrl.current = ctrl.robot.state()
        payload = NS(samples=[[0., 0., -.06]], obstacles=[[.1, 0, 1.]])
        with patch.object(precision, 'estimate_payload', return_value=payload) as estimate:
            plan = ctrl.dispatch('preview', args)
            self.assertTrue(plan['ok'])
            self.assertEqual(plan['carry']['status'], 'visible_conflict')
            np.testing.assert_allclose(plan['carry']['raised_target_xyz'], [.2, 0, 1.08])
            self.assertEqual(ctrl.dispatch('preview', args), plan)
            estimate.assert_called_once_with((anchor, views[0]), ctrl.current, views[1])
        self.assertEqual(ctrl.step, 0)
        self.assertFalse(ctrl.paired.history)
        carry.after_action(close, ctrl.current, None, False)
        self.assertNotIn('carry', ctrl.dispatch('preview', args))

    def test_carry_preview_insufficient_depth_and_measured_slip(self):
        carry = precision.CarryPreview(lambda a,b: ([], []))
        grip = NS(step=1, eef_pos=(0, 0, .9))
        lift = NS(step=2, eef_pos=(0, 0, 1.))
        path = [[.2, 0, 1.]]
        carry.after_action(NS(steps=2, action='gripper', holding=True), grip, None, True)
        with patch.object(precision, 'estimate_payload', side_effect=PlanRejected('occluded')):
            self.assertEqual(carry.inspect(lift, path, 'xyz'), dict(status='insufficient_evidence'))
        slip = NS(steps=3, action='move', holding=True, diagnostic=NS(possible_slip=True))
        carry.after_action(slip, lift, 'stalled', True)
        self.assertIsNone(carry.inspect(lift, path, 'xyz'))

    def test_carry_preview_raises_pose_without_dropping_orientation(self):
        carry = precision.CarryPreview(lambda a,b: ([], []))
        carry.grasp = NS(step=0, eef_pos=(0, 0, .9))
        state = NS(step=1, eef_pos=(0, 0, 1.), eef_quat=(0, 0, 0, 1))
        offset = .08/np.sqrt(2)
        payload = NS(samples=[[.08, 0, -.02]], obstacles=[[.1+offset, offset, .98]])
        grip_rotation = so3.exp([0., 0., np.pi/2])
        pose = [.2, 0, 1., *so3.angles(grip_rotation)]
        with patch.object(precision, 'estimate_payload', return_value=payload):
            result = carry.inspect(state, [pose], 'pose')
        self.assertEqual(result['status'], 'visible_conflict')
        self.assertNotIn('raised_target_xyz', result)
        self.assertEqual(result['raised_pose'][3:], pose[3:])
        self.assertGreater(result['raised_pose'][2], pose[2])

    def test_delta_conventions(self):
        s = self.ctrl.current
        path, kind, speed = precision.path(s, ['arm',[.01,0,0,0,.3,0],None,'delta',.4,[]])
        self.assertEqual((kind,speed), ('delta',.4))
        np.testing.assert_allclose(path[0][:3], [.01,0,1])
        np.testing.assert_allclose(so3.hand(path[0][3:]),so3.measured(s.eef_quat) @ so3.exp([0,.3,0]),atol=1e-8)

    def test_reject_invalid_before_motion(self):
        for args in (([0,0,1],None,'delta',1,[[0,0,1]]),
                     ([0,0,1],None,'pose',1,[[0,0,1,0,0]]),
                     ([0,0,np.nan],None,'pose',1,[]),
                     ([0,0,1],None,'pose',0,[]),
                     ([0,0,1],None,'pose',1,[[0,0,1]]*8),
                     ([0,0,0,0,0,4],None,'delta',1,[])):
            with self.assertRaises(ValueError):
                self.ctrl.dispatch('move',['arm',*args])
        self.assertFalse(self.ctrl.paired.history)
        self.assertEqual(self.ctrl.step,0)

    def test_motion_worker_and_previews(self):
        seen=[]
        def preview(points,speed,**opts):
            seen.append((points,speed,opts))
            return dict(ok=True,planned_steps=4)
        self.kit._contact_preview=preview
        def reply(packet,images,deadline):
            json.dumps(packet,allow_nan=False)
            if packet['turn']==1:
                self.assertTrue(packet['capabilities']['precision_motion'])
                self.assertIn('jaw_axis',packet['state']['arm'])
                return """assert robo.move(delta=[.005,0,0],speed=.4,preview=True).ok
assert robo.move(pose=[.1,0,1,0,0],via=[[.05,0,1,0,0]],preview=True).ok
assert robo.move('arm',[.1,0,1],rot=[1,0,0,0],preview=True).ok
assert not memory
print('ready')"""
            self.assertIn('ready',packet['output'])
            self.assertFalse(packet['measured_actions'])
            return 'FINISH'
        result=policy.run(self.kit,'verify',reply,lambda row:None,control_budget=50,
                          turns=2,seconds=30,camera_source='test',spawn=fixed_script,
                          review_actions=True,contact_motion=True,precision_motion=True)
        self.assertEqual(result['step'],0)
        self.assertEqual(len(seen),3)
        self.assertTrue(seen[0][2]['relative'])
        self.assertEqual(len(seen[1][0]),2)
        self.assertEqual(len(seen[2][0][0]),6)

    def test_stall_pair_is_fresh_and_sent_once(self):
        ctrl=self.ctrl
        ctrl.capture()
        start=ctrl.frame('wrist').id
        self.kit.robo.step=1
        self.kit.robo.pos[0]=.02
        self.kit.robo.ticks=4
        ctrl.frames.clear()
        ctrl.current=ctrl.robot.state()
        r=NS(action='move',status='stalled',steps=4,error=None,terminated=False,
             truncated=False,control_steps_left=46,actual_delta=(.02,0,0),before=start,
             after=ctrl.frame('wrist').id,target=(.08,0,1),id=0,holding=None,
             tolerance_m=.012,opening_m=.08,relative=True)
        ctrl.paired.record(r,0,'stalled')
        frames=ctrl.capture()
        self.assertEqual(list(frames),['agentview','wrist','before_agentview','before_wrist'])
        packet={}
        ctrl.enrich(packet,None)
        self.assertEqual(packet['review']['actual_xyz_mm'],[20,0,0])
        self.assertEqual(len(packet['measured_actions']),1)
        self.assertEqual(len(ctrl.capture()),2)
        ctrl.paired.record(NS(**{**vars(r),'steps':0}),4,'rejected')
        self.assertEqual(len(ctrl.paired.history),1)

    def test_delta_reaches_native_controller_and_history_filters_zero_steps(self):
        kit=self.kit
        seen=[]
        def move(**options):
            seen.append(options)
            n=len(seen)
            if n==1:
                kit.robo.ticks+=3
                kit.robo.step+=1
                kit.robo.pos[0]+=.009
            return NS(actual_delta=(.009 if n==1 else 0.,0.,0.),steps=3 if n==1 else 0,
                      tolerance_m=.002,holding=None,control_steps_left=47,action='move',
                      status='reached' if n==1 else 'ik_unverified',ok=n==1,
                      target=(.01,0,1),relative=True,opening_m=.08,error_m=.001)
        kit._globals['robo'].move=move
        def reply(packet,images,deadline):
            if packet['turn']==1:
                return """assert robo.move(delta=[.01,0,0],speed=.4).ok
assert not robo.move(delta=[.02,0,0]).ok
assert len(memory)==1
print('passed')"""
            self.assertIn('passed',packet['output'])
            self.assertEqual(len(packet['measured_actions']),1)
            self.assertEqual(packet['state']['step'],3)
            return 'FINISH'
        policy.run(kit,'verify',reply,lambda row:None,control_budget=50,turns=2,
                   seconds=30,camera_source='test',spawn=fixed_script,
                   review_actions=True,contact_motion=True,precision_motion=True)
        self.assertEqual(seen[0],dict(delta=[.01,0,0],speed=.4))
