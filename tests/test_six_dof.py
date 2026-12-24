"""6 DoF controls. Exercise the real feedback path without a model or a simulator."""
from math import pi, sin, cos
from types import SimpleNamespace as NS
import unittest

import numpy as np

from simpleharness import so3
from simpleharness.duplex import verified
from simpleharness.libero_rgb import prompt
from simpleharness.panda import _forward, _task
from simpleharness.phases import normalize
from simpleharness.progress import ProgressMonitor
from simpleharness.rgb import bind_rgb
from simpleharness.trajectory import (Profile, ThroughProfile, ANGULAR_SPEED, DT, _difference, track)
from test_trajectory import Driver


class Rotations(unittest.TestCase):
    def test_canonical_and_poles(self):
        rng = np.random.default_rng(173)
        for p in [0., 1.e-12, .4, -.2, pi/2, pi-1.e-10, pi, -pi] + list(rng.uniform(-pi, pi, 80)):
            y, r = rng.uniform(-pi, pi, 2)
            rot = so3.hand((p,y,r))
            np.testing.assert_allclose(so3.hand(so3.angles(rot)), rot, atol=3.e-10)
            np.testing.assert_allclose(rot[:,2], [-sin(y)*sin(p),cos(y)*sin(p),-cos(p)], atol=1.e-10)
        np.testing.assert_allclose(so3.hand((0,.4,.3)),so3.hand((0,.1,0)),atol=1.e-10)

    def test_shortest_rotation(self):
        axis = np.array([2.,-2.,1.])/3.
        for theta in [0., 1.e-12, pi-1.e-8, pi, pi+1.e-8, 2*pi-.01]:
            R = so3.exp(axis*theta)
            v = so3.log(R)
            self.assertLessEqual(np.linalg.norm(v), pi+1.e-10)
            np.testing.assert_allclose(so3.exp(v), R, atol=1.e-9)
        for bad in [(0,0,0,0), (0,0,float('nan'),1), (0,0,1)]:
            with self.assertRaises(ValueError):
                so3.measured(bad)

    def test_roll_at_tilt_preserves_approach(self):
        a=.27
        state=NS(eef_quat=(cos(a/2),0,0,-sin(a/2)),eef_pos=(1.,2.,3.))
        end=so3.relative(state,[0.,0.,.1,0.,0.,pi/2])
        before=so3.measured(state.eef_quat)
        R=so3.hand(end[3:])
        np.testing.assert_allclose(R[:,2],before[:,2],atol=1.e-12)
        np.testing.assert_allclose(R[:,0],before[:,1],atol=1.e-12)
        self.assertAlmostEqual(end[2],3.1)
        with self.assertRaises(ValueError):
            so3.relative(state,[0.,0.,0.,0.,0.,pi+.1])

    def test_jacobian_uses_all_axes(self):
        q = np.array([.2,-.4,.1,-2.3,.3,2.1,.45])
        base=(np.array([.1,.2,.3]),so3.exp([.2,-.1,.3]))
        p,R,_,_=_forward(q)
        target=(*list(base[0]+base[1]@p),*so3.angles(base[1]@R))
        error,jac=_task(q,base,target)
        self.assertEqual(jac.shape,(6,7))
        np.testing.assert_allclose(error,0.,atol=1.e-12)
        for j,d in enumerate(np.eye(7)*1.e-7):
            shifted,_=_task(q+d,base,target)
            np.testing.assert_allclose((error-shifted)/1.e-7,jac[:,j],atol=1.e-6)

    def test_short_arc_across_pi(self):
        begin=np.r_[np.zeros(3),so3.log(so3.hand((0.,0.,pi-.05)))]
        end=np.r_[np.zeros(3),so3.log(so3.hand((0.,0.,-pi+.05)))]
        path=Profile(begin,end,.7)
        self.assertAlmostEqual(np.linalg.norm(path.delta[3:]),.1)
        self.assertLess(path.steps,10)
        np.testing.assert_allclose(_difference(path.at(path.steps),end),0.,atol=1.e-10)

    def test_blended_pose_bound(self):
        def pose(x,p,r):
            return np.r_[x,0.,0.,so3.log(so3.hand((p,.12,r)))]
        start,via,goal=pose(0.,.04,.01),pose(.06,.15,.13),pose(.12,.2,.27)
        path=ThroughProfile(start,[via,goal],.75,.012)
        for i in range(path.steps):
            w=_difference(path.at(i+1),path.at(i))[3:]/DT
            self.assertLessEqual(np.linalg.norm(w),.75*ANGULAR_SPEED+1.e-8)
        np.testing.assert_allclose(_difference(path.at(path.steps),goal),0.,atol=1.e-9)

    def test_leading_small_turn_does_not_mask_a_frozen_channel(self):
        from simpleharness.trajectory import _lagging
        lead = np.array([0., 0., 0., 0., -.015, 0.])
        step = np.array([0., 0., 0., 0., .004, 0.])
        zero = np.zeros(6)
        tol = (.012, .011)
        self.assertFalse(_lagging(lead, step, step, tol)[1])
        self.assertTrue(_lagging(lead, step, zero, tol)[1])
        self.assertTrue(_lagging(lead, zero, step, tol)[1])
        self.assertTrue(_lagging(lead * 10, step, step, tol)[1])
        lag = lead.copy()
        lag[0] = .025
        self.assertTrue(_lagging(lag, step, step, tol)[0])

    def test_full_rotation_stall_even_if_xyz_already_correct(self):
        d=Driver(frozen=True)
        result,trace=track(d,[0,0,0],max_steps=80,hand_angles=(.7,-pi/2,-pi/2))
        self.assertEqual(trace['status'],'stalled')
        self.assertEqual(result['final_dist_m'],0.)
        self.assertGreater(trace['orientation_error_rad'],.6)
        self.assertTrue(any(abs(ctrl[4])>.001 for ctrl in d.log))
        self.assertTrue(all(np.max(np.abs(ctrl))<=1. for ctrl in d.log))

    def test_legacy_motion_and_six_waypoint(self):
        self.assertEqual(len(normalize(["fly",[[0.]*6,[.02]*6]])[1]),2)
        with self.assertRaises(ValueError):
            normalize(["fly",[[0.]*5,[0.]*6]])
        self.assertIn("pose6",prompt("test",steps=100,turns=4,seconds=10,six_dof=True))
        self.assertNotIn("pose6",prompt("test",steps=100,turns=4,seconds=10))

    def test_fine_turns_reach_controller_and_diagnostics(self):
        from simpleharness.diagnostics import diagnose

        class Sim(Driver):
            def _step_env(self, action):
                super()._step_env(action)
                # Ideal feedback for a single degree of positive hand Z (negative world Z).
                if action[5] < 0:
                    self.q = (cos(pi/360), -sin(pi/360), 0., 0.)

        progress = ProgressMonitor(Sim, adaptive=True, trajectory=True)
        for key in ('delta', 'pose'):
            with self.subTest(key=key):
                d = Sim()
                def state():
                    return NS(step=len(d.log), joint_pos=None, eef_pos=d.xyz, eef_quat=d.q,
                              eef_pitch=0., eef_yaw=0., gripper_opening=.023,
                              gripper_qpos=(.011,-.012), terminated=False, truncated=False)
                raw = NS(state=state, move_pose=d.move_pose, image=lambda *a,**k:np.zeros((3,3,3),np.uint8))
                host = NS(_globals={}, _cell_index=1, robo=raw)
                bind_rgb(host, control_steps=d.recorded_frame_count, control_budget=12,
                         progress=progress, preflight=lambda *args:'verified', diagnose=diagnose)
                robot = host._globals['robo']
                t = robot.move(**{key:[0., 0., 0., 0., 0., pi/180]})
                self.assertTrue(t.ok)
                self.assertGreater(t.steps, 0)
                self.assertAlmostEqual(t.orientation_tolerance_rad, .005)
                self.assertLess(t.orientation_error_rad, 1.e-8)
                self.assertGreater(t.diagnostic.angle_gain_rad, 0.)
                self.assertIsNone(progress.hand_angles)

    def test_unverified_pose_never_moves(self):
        class Sim(Driver):
            pass
        d=Sim()
        progress=ProgressMonitor(Sim,adaptive=True,trajectory=True)
        def state():
            return NS(step=len(d.log),joint_pos=None,eef_pos=d.xyz,eef_quat=d.q,
                      eef_pitch=0.,eef_yaw=0.,gripper_opening=.023,gripper_qpos=(.011,-.012),
                      terminated=False,truncated=False)
        raw=NS(state=state,move_pose=d.move_pose,image=lambda *a,**k:np.zeros((3,3,3),np.uint8))
        host=NS(_globals={},_cell_index=1,robo=raw)
        bind_rgb(host,control_steps=d.recorded_frame_count,control_budget=10,
                 progress=progress,preflight=lambda *args:'ik_unverified')
        robot=host._globals['robo']
        np.testing.assert_allclose(robot.state().pose6,np.zeros(6),atol=1.e-12)
        t=robot.move(delta=[0.,0.,0.,0.,.25,0.])
        self.assertEqual(t.status,'ik_unverified')
        self.assertFalse(t.ok)
        self.assertAlmostEqual(t.orientation_error_rad,.25)
        self.assertEqual(d.log,[])

    def test_handoff_checks_third_rotation(self):
        before=NS(step=0,gripper_opening=.08)
        after=NS(step=1,gripper_opening=.08,terminated=False,truncated=False,
                 eef_pos=(0.,0.,0.),eef_quat=(1.,0.,0.,0.),eef_pitch=0.,eef_yaw=0.)
        t=NS(ok=True,status='reached',preflight='verified',steps=1,holding=False,tolerance_m=.012)
        self.assertTrue(verified(before,[0.]*6,t,after))
        self.assertFalse(verified(before,[0.]*5+[.1],t,after))
