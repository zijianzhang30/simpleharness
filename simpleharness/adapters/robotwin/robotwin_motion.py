"""RoboTwin dual ALOHA-AgileX mounts. Read the benchmark's own URDF."""
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
from scipy.spatial.transform import Rotation
import yaml

from simpleharness.manipulation.x5_session import Session, optical_camera, rgb
from simpleharness.manipulation.x5 import ARMS, X5Chain, read_arm, transform, vector


def load_chains(robot_config):
    path = Path(robot_config)
    config = yaml.safe_load(path.read_text())
    urdf = ElementTree.parse(path.parent / config['urdf_path'])
    x, y, z, w, i, j, k = config['robot_pose'][0]
    root = transform([x, y, z], Rotation.from_quat([i, j, k, w]).as_matrix())
    result = {}
    for index, arm in enumerate(ARMS):
        names = config['arm_joints_name'][index]
        link = urdf.find(f"./joint[@name='{names[0]}']/parent").get('link')
        mount = urdf.find(f"./joint/child[@link='{link}']/..")
        if mount.get('type') != 'fixed' or mount.find('parent').get('link') != 'footprint':
            raise ValueError('Expected fixed RoboTwin arm mount')
        origin = mount.find('origin')
        rotation = Rotation.from_euler('xyz', vector(origin, 'rpy')).as_matrix()
        base = root @ transform(vector(origin, 'xyz'), rotation)
        # Keep the existing policy's pad reference, distinct from planner gripper_bias.
        body, limits = read_arm(urdf, link, names, config['move_group'][index], .143)
        result[arm] = X5Chain(body, base, limits)
    return result


class RoboTwin(Session):
    """One official RoboTwin task configured for RGB and qpos actions."""
    @classmethod
    def open(cls, env, root):
        return cls(env, load_chains(Path(root)/'assets/embodiments/aloha-agilex/config.yml'))

    @property
    def step(self):
        return int(self.env.take_action_cnt)

    @property
    def over(self):
        return bool(self.env.eval_success or self.step >= self.env.step_lim)

    def _read(self):
        robot = self.env.robot
        joints, commands, gaps = {}, {}, {}
        for a in ARMS:
            q = getattr(robot, f'get_{a}_arm_real_jointState')()
            joints[a], commands[a] = q[:6], q[6]
            entity = getattr(robot, a+'_entity')
            active = entity.get_active_joints()
            fingers = getattr(robot, a+'_gripper')
            positions = entity.get_qpos()
            gaps[a] = max(0., sum(float(positions[active.index(f[0])]) for f in fingers))
        views = self.env.get_obs()['observation']
        images, cameras = {}, {}
        for key, name in [('head_camera', 'head'), ('left_camera', 'left_wrist'),
                          ('right_camera', 'right_wrist')]:
            view = views[key]
            pixels = images[name] = rgb(view['rgb'])
            cameras[name] = optical_camera(pixels, view['intrinsic_cv'], view['cam2world_gl'])
        return joints, commands, gaps, images, cameras

    def _send(self, plan, i):
        action = np.concatenate([np.r_[plan.joints[a][i], plan.commands[a][i]] for a in ARMS])
        self.env.take_action(action, action_type='qpos')
