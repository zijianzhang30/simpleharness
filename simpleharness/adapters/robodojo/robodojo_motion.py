"""SimpleHarness joint targets for RoboDojo's dual X5. No simulator imports."""
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
from scipy.spatial.transform import Rotation
import yaml

from simpleharness.manipulation.x5_session import Session, optical_camera, rgb
from simpleharness.manipulation.x5 import ARMS, X5Chain, read_arm, transform, vector


def load_chains(robot_config, dual_config):
    config = yaml.safe_load(Path(robot_config).read_text())
    robots = yaml.safe_load(Path(dual_config).read_text())['robots']
    if len(robots) != 2 or any(r['robot_name'] != 'x5' for r in robots):
        raise ValueError('Expected two X5 arms')
    urdf = ElementTree.parse(Path(robot_config).parent / config['urdf_path'])
    body, limits = read_arm(urdf, config['base_link'], config['arm_joints_name'],
                            config['ee_link'], config['gripper_bias'])
    result = {}
    for arm, robot in zip(ARMS, robots):
        w, x, y, z = robot['default_root_rot']
        rot = Rotation.from_quat([x, y, z, w]).as_matrix()
        result[arm] = X5Chain(body, transform(robot['default_root_pos'], rot), limits)
    return result


def camera_rig(root):
    """Nominal RGB calibration from the published mount geometry and camera templates."""
    import ast
    camera = root/'env_cfg/camera'
    robot = root/'Assets/Robots/x5'
    config = yaml.safe_load((robot/'robot_config.yml').read_text())
    urdf = ElementTree.parse(robot/config['urdf_path'])
    head = yaml.safe_load((camera/'camera_config.yml').read_text())['cam_head']['camera']
    wrist, = config['camera']
    templates = {}
    for node in ast.parse((camera/'template.py').read_text()).body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in ('D435', 'GEMINI_345LG'):
                templates[name] = ast.literal_eval(node.value)

    def calibrated(spec, base):
        params = templates[spec['type'].upper()]
        width, height = params['resolution']
        f = width*params['focal_length']/params['horizontal_aperture']
        k = [[f, 0, width/2], [0, f, height/2], [0, 0, 1]]
        rot = Rotation.from_euler('XYZ', spec['ori'], degrees=True).as_matrix()
        return (height, width), k, base @ transform(spec['pos'], rot)

    mount = np.eye(4)
    for name in ('hand_to_camera_mount', 'camera_joint'):
        node = urdf.find(f"./joint[@name='{name}']/origin")
        rot = Rotation.from_euler('xyz', vector(node, 'rpy')).as_matrix()
        mount = mount @ transform(vector(node, 'xyz'), rot)
    return dict(head=calibrated(head, np.eye(4)), wrist=calibrated(wrist, mount))


class RoboDojo(Session):
    """RoboDojo single-environment evaluation client, using applied gripper commands."""
    @classmethod
    def open(cls, env, root):
        root = Path(root)
        chains = load_chains(root/'Assets/Robots/x5/robot_config.yml',
                             root/'env_cfg/robot/dual_x5.yml')
        session = cls(env, chains)
        session.rig = camera_rig(root)
        return session

    @property
    def step(self):
        return int(self.env.take_action_cnt[0])

    @property
    def over(self):
        # is_episode_end runs the reward manager. Evaluate it once per native step.
        step = self.step
        if getattr(self, '_checked_step', None) != step:
            self._ended = bool(self.env.is_episode_end())
            self._checked_step = step
        return self._ended

    def _read(self):
        frame = self.env.get_obs()
        state = frame['state']
        joints = {a: state[a+'_arm_joint_state'] for a in ARMS}
        commands = {a: state[a+'_ee_joint_state'][0] for a in ARMS}
        images, cameras = {}, {}
        for name in ('head', 'left_wrist', 'right_wrist'):
            view = frame['vision']['cam_'+name]
            images[name] = rgb(view['color'])
            if 'intrinsic_matrix' in view and 'extrinsic_matrix' in view:
                cameras[name] = optical_camera(images[name], view['intrinsic_matrix'],
                                               view['extrinsic_matrix'])
            elif hasattr(self, 'rig'):
                shape, k, pose = self.rig['head' if name == 'head' else 'wrist']
                if images[name].shape[:2] != shape:
                    raise ValueError('Unexpected RGB calibration resolution')
                if name != 'head':
                    arm = name.split('_')[0]
                    pose = self.motion.chains[arm].flange(joints[arm]) @ pose
                cameras[name] = optical_camera(images[name], k, pose)
        return joints, commands, dict.fromkeys(ARMS), images, cameras

    def _send(self, plan, i):
        action = {}
        for a in ARMS:
            action[a+'_arm_joint_state'] = plan.joints[a][i].tolist()
            action[a+'_ee_joint_state'] = [float(plan.commands[a][i])]
        self.env.take_action(action)
