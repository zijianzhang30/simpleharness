"""Host-side API for one already initialized benchmark episode."""
import numpy as np

from simpleharness.perception.geometry import Camera
from .x5 import ARMS
from .x5_motion import Motion


def rgb(image):
    pixels = np.asarray(image)
    if pixels.ndim != 3 or pixels.shape[2] not in (3, 4) or pixels.dtype != np.uint8:
        raise ValueError('Expected RGB or RGBA bytes')
    return pixels[:, :, :3].copy()


def optical_camera(pixels, intrinsic, camera_gl):
    k = np.array(intrinsic, float)
    k[:2, 2] -= .5
    pose = np.asarray(camera_gl) @ np.diag([1., -1., -1., 1.])
    return Camera(k, pose, pixels.shape[1], pixels.shape[0])


class Session:
    def __init__(self, env, chains):
        self.env = env
        self.motion = Motion(chains)

    def observe(self):
        if self.over:
            raise ValueError('Episode ended')
        joints, commands, gaps, images, cameras = self._read()
        arms = {}
        for a in ARMS:
            q = self.motion.state(a, joints[a])['joints']
            pose = self.motion.chains[a].grasp_pose(q)
            if not 0 <= commands[a] <= 1:
                raise ValueError('Invalid gripper command')
            arms[a] = dict(q=q.tolist(), xyz=pose[:3, 3].tolist(), R=pose[:3, :3].tolist(),
                           command=float(commands[a]), gap=gaps[a])
        return dict(step=self.step, remaining=self.env.step_lim-self.step,
                    arms=arms, images=images, cameras=cameras)

    def _run(self, make_plan, preview):
        state = self.observe()
        arms = state['arms']
        plan = make_plan({a: arms[a]['q'] for a in ARMS},
                         {a: arms[a]['command'] for a in ARMS}, budget=state['remaining'])
        if preview:
            return plan
        for i in range(plan.steps):
            if self.over:
                break
            before = self.step
            self._send(plan, i)
            if self.step != before+1:
                raise RuntimeError('Unexpected native action count')
        return dict(steps_used=self.step-state['step'], planned=plan.steps, over=self.over)

    def move(self, poses=None, grips=None, *, linear=False, preview=False, wrist_flip=False):
        def make_plan(q, commands, budget):
            return self.motion.preview(q, commands, poses or {}, grips=grips, linear=linear,
                                       wrist_flip=wrist_flip, budget=budget)
        return self._run(make_plan, preview)

    def carry(self, center, separation=None, *, preview=False):
        """Preserve specified TCP offsets. No assumption of measured contact."""
        def make_plan(q, commands, budget):
            return self.motion.carry(q, commands, center, separation, budget=budget)
        return self._run(make_plan, preview)
