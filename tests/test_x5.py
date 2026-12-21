"""Offline checks for the shared planner and the two native command formats."""
import unittest
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from simpleharness.robodojo_motion import RoboDojo
from simpleharness.robotwin_motion import RoboTwin
from simpleharness.x5 import ARMS, X5Chain, transform
from simpleharness.x5_motion import Motion


def chains():
    axes = np.eye(3)[[2, 1, 1, 0, 1, 0]]
    joints = [dict(xyz=[.06, 0, .02], rpy=[0, 0, .03], axis=a) for a in axes]
    return {a: X5Chain(dict(joints=joints, tcp=[.145, 0, 0]),
                       transform([0., y, 0.], np.eye(3)), [(-3., 3.)]*6)
            for a, y in zip(ARMS, (-.3, .3))}


class Planning(unittest.TestCase):
    def setUp(self):
        self.motion = Motion(chains())
        self.q = {a: np.array([0., .35, -.7, .3, -.3, .1]) for a in ARMS}
        self.g = dict.fromkeys(ARMS, 1.)

    def test_jacobian(self):
        chain = self.motion.chains['left']
        q = self.q['left']
        j, p = chain.jacobian(q)
        for col, dq in enumerate(np.eye(6)*1e-6):
            n = chain.grasp_pose(q+dq)
            turn = Rotation.from_matrix(n[:3,:3] @ p[:3,:3].T).as_rotvec()
            actual = np.r_[n[:3,3]-p[:3,3], turn]/1e-6
            np.testing.assert_allclose(actual, j[:,col], atol=1e-6)

    def test_cartesian_and_stationary(self):
        chain = self.motion.chains['left']
        goal = chain.grasp_pose(self.q['left']+.015)
        p = self.motion.preview(self.q, self.g, {'left': (goal[:3,3], goal[:3,:3])},
                                grips={'right': 0.}, linear=True)
        self.assertGreaterEqual(p.steps, 6)
        self.assertEqual(p.commands['right'][-1], 0.)
        np.testing.assert_allclose(chain.grasp_pose(p.joints['left'][-1]), goal, atol=.003)
        for q in p.joints['right']:
            np.testing.assert_allclose(q, self.q['right'])

    def test_reject_limits_and_overlap(self):
        with self.assertRaises(ValueError):
            self.motion.preview(self.q, self.g, {}, grips={'left': 0.}, budget=1)
        with self.assertRaises(ValueError):
            self.motion.preview(self.q, self.g, {}, joint_targets={'left':[8.]*6})
        self.motion.chains['right'] = self.motion.chains['left']
        with self.assertRaises(ValueError):
            self.motion.preview(self.q, self.g, {})


class NativeAdapters(unittest.TestCase):
    def test_dojo_commands_and_end(self):
        class Env:
            step_lim = 30
            take_action_cnt = [0]
            actions = []
            checks = 0

            def is_episode_end(self):
                self.checks += 1
                return len(self.actions) >= 2

            def get_obs(self):
                state = {}
                for a in ARMS:
                    state[a+'_arm_joint_state'] = [0.]*6
                    state[a+'_ee_joint_state'] = [1.]
                view = dict(color=np.zeros((2,3,4), np.uint8), depth='ignored')
                return dict(state=state, vision=dict.fromkeys(
                    ['cam_head', 'cam_left_wrist', 'cam_right_wrist'], view))

            def take_action(self, action):
                self.actions.append(action)
                self.take_action_cnt[0] += 1

        env = Env()
        robot = RoboDojo(env, chains())
        obs = robot.observe()
        self.assertIsNone(obs['arms']['left']['gap'])
        self.assertEqual(obs['images']['head'].shape, (2,3,3))
        self.assertFalse(obs['cameras'])
        robot.move(grips={'left':0.}, preview=True)
        self.assertFalse(env.actions)
        self.assertTrue(robot.move(grips={'left':0.})['over'])
        self.assertEqual(len(env.actions), 2)
        self.assertEqual(env.checks, 3)
        self.assertEqual(env.actions[-1]['right_ee_joint_state'], [1.])
        self.assertEqual(len(env.actions[-1]['left_arm_joint_state']), 6)
        with self.assertRaises(ValueError):
            robot.move(grips={'right':1.})

    def test_twin_action_and_gap(self):
        entity = SimpleNamespace(get_active_joints=lambda:[1,2], get_qpos=lambda:[.011,.012])
        arm = SimpleNamespace()
        for a in ARMS:
            setattr(arm, a+'_entity', entity)
            setattr(arm, a+'_gripper', [(1,), (2,)])
            setattr(arm, 'get_'+a+'_arm_real_jointState', lambda: [0.]*6+[1.])
        view = dict(rgb=np.zeros((2,3,3), np.uint8), intrinsic_cv=np.eye(3),
                    cam2world_gl=np.eye(4))
        obs = dict(observation=dict.fromkeys(['head_camera','left_camera','right_camera'],view))
        env = SimpleNamespace(robot=arm, get_obs=lambda:obs, step_lim=20,
                              take_action_cnt=0, eval_success=False)
        def send(action, action_type):
            self.assertEqual(action_type, 'qpos')
            self.assertEqual(action.shape, (14,))
            self.assertLess(action[6], action[13])
            env.take_action_cnt += 1
            env.eval_success = True
        env.take_action = send
        robot = RoboTwin(env, chains())
        self.assertAlmostEqual(robot.observe()['arms']['right']['gap'], .023)
        self.assertEqual(robot.move(grips={'left':0.})['steps_used'], 1)
