import unittest
from types import SimpleNamespace as NS

import numpy as np

from simpleharness.geometry import Camera
from simpleharness.planning import JointPlan, PlanRejected, check_payload, cloud
from simpleharness.rgb import bind_rgb


class PlanningTests(unittest.TestCase):
    def test_aligned_cloud(self):
        z = np.array([[1., np.nan, 2.], [1., 2., 3.]])
        a = Camera(np.eye(3), np.eye(4), 3, 2)
        b = Camera(np.eye(3), np.eye(4), 3, 2, mirror_columns=True)
        np.testing.assert_allclose(cloud(a,z), cloud(b,z[:,::-1]))
        with self.assertRaises(PlanRejected):
            cloud(a,z*0)

    def test_joint_validation(self):
        start, end = np.zeros(6), np.full(6, .1)
        for q in [np.zeros((2, 7)), [start, start], [start, end+np.nan], [start, end+1, end],
                  [start, end+.02, end]]:
            with self.assertRaises(PlanRejected):
                JointPlan(q,.02).validate(start,end,-.1,.1)
        JointPlan([start,end],.02).validate(start,end,-.1,.1)

    def test_cup_cannot_pass_where_empty_hand_fits(self):
        # Synthetic opening 12 cm wide. The cup projects 3 cm to one side.
        poses = np.repeat(np.eye(4)[None], 101, axis=0)
        poses[:,0,3] = np.linspace(-.1,.1,101)
        edges = [[0.,-.06,0.],[0.,.06,0.]]
        hand = [[0.,0.,0.,.025]]
        check_payload(edges, poses, hand)
        check_payload(edges, poses, hand+[[0.,0.,0.,.045]])
        with self.assertRaises(PlanRejected):
            check_payload(edges, poses, hand+[[0.,.03,0.,.045]])
        with self.assertRaises(PlanRejected):
            check_payload([], poses, hand)

    def test_start_clearance_distinguishes_static_gap_from_sweep_bound(self):
        poses = np.repeat(np.eye(4)[None], 2, axis=0)
        poses[1, 0, 3] = .02
        hand = [[0., 0., 0., .025]]
        with self.assertRaisesRegex(PlanRejected, 'clearance at start.*9.0 mm.*Changing the goal'):
            check_payload([[-.034, 0., 0.]], poses, hand)
        # The start alone passes with 14 mm. The 10 mm half-step bound
        # still rejects this segment and a different path could help.
        with self.assertRaisesRegex(PlanRejected, 'unverified near world XYZ .*sample 0/1'):
            check_payload([[-.039, 0., 0.]], poses, hand)

    def test_rejection_never_dispatches_or_falls_back(self):
        calls = []
        state = NS(step=0, joint_pos=(0.,)*7, eef_pos=(0.,0.,0.), eef_quat=(1.,0.,0.,0.),
                   eef_pitch=0., eef_yaw=0., gripper_opening=.08,
                   gripper_qpos=(.04,-.04), terminated=False, truncated=False)
        def reject(*args):
            calls.append(args)
            raise PlanRejected("obstructed")
        host = NS(_globals={}, _cell_index=1, robo=NS(state=lambda:state,
                  image=lambda *a, **kw:np.zeros((2,2,3),np.uint8),
                  move_pose=lambda **kw:self.fail("unexpected command")))
        bind_rgb(host, preflight=lambda *args:"verified", control_steps=lambda:0,
                 progress=NS(adaptive=True,trajectory=True,gaps=[]), dual_rgb=True,
                 camera_reader=lambda *a:Camera(np.eye(3),np.eye(4),2,2),
                 depth_reader=lambda *a:np.ones((2,2)), segment_cells=True,
                 planner=NS(plan=reject))
        move=host._globals["robo"].move
        t=move(delta=[.04,0,0])
        self.assertEqual((t.status,t.steps,t.ok),("rejected",0,False))
        with self.assertRaises(RuntimeError):
            move(delta=[.03,0,0])
        host._cell_index+=1
        self.assertEqual(move(delta=[.03,0,0],grip=1).status,"rejected")
        self.assertEqual(len(calls),1)
