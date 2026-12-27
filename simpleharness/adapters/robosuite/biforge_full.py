"""BiForge phase1 no-Skill full policy with native Panda proprioception and seven-joint actuation."""
from types import SimpleNamespace

from simpleharness.core.episode import GUIDE,loop,program
from simpleharness.manipulation.aligned import Controller
from simpleharness.manipulation.aligned_motion import HexaMotion
from simpleharness.perception.geometry import Camera

PANDA_API = """robo.state() gives step, remaining and per-arm xyz, R, q, command and gap.
robo.observe(camera) gives an RGB frame with .rgb and .cam. Pixel order is row, column.
robo.move(arm,xyz,rot=None,linear=False) targets a world pose. None keeps orientation.
A scalar is top-down closing yaw in radians. Matrix columns are approach, closing
axis and their cross product. A quaternion is WXYZ. robo.sync(left,right,linear=False)
accepts two (xyz,rot) poses. robo.act(poses={arm:(xyz,rot)},grips={arm:opening},
linear=False,preview=True) previews without moving. Explicitly set preview=False
to execute a checked target. Use robo.wait(n) to hold for n control steps.
"""


class PandaSource:
    camera_source='simulator'
    # The commanded opening leads the measured Panda finger positions.
    squeeze_settle_steps = 20

    def __init__(self,world):
        self.world=world
        self.env=SimpleNamespace(step_lim=world.native.horizon)
    @property
    def step(self):return self.world.step
    @property
    def over(self):return self.world.over
    def proprio(self):return self.world.proprio()
    def capture(self):
        frames=self.world.images()
        cameras={cam:Camera(*self.world.calibration(cam),rgb.shape[1],rgb.shape[0]) for cam,rgb in frames.items()}
        return frames,cameras
    def _read(self):return (*self.proprio(),*self.capture())
    def _send(self,plan,i):
        self.world.control({a:plan.joints[a][i] for a in self.world.arms},
                           {a:plan.commands[a][i] for a in self.world.arms})

class PandaMotion(HexaMotion):
    def __init__(self,world):
        # Use the seven-joint IK shipped with the robosuite release. The X5
        # motion_dependency() fallback is pinned to a different implementation.
        from hexashell.motion import ik
        from .panda_chains import panda_rig
        _,self.chains=panda_rig(world)
        self.ik=ik
        self.speed=ik.speed_named('v2')
        self.grippers = world.has_gripper

    def plan(self, arms, poses, grips, budget, **kwargs):
        if any(not self.grippers.get(a, True) for a in grips):
            raise ValueError('This wrist has a fixed tool and no actuated gripper')
        return super().plan(arms, poses, grips, budget, **kwargs)


def run(world,instruction,reply,record,spawn):
    controller=Controller(PandaSource(world),'robosuite',PandaMotion(world))
    plate=not any(world.has_gripper.values())
    extra=('Both tools are fixed to their wrists; no movable fingers on this task.' if plate else
           'Both Panda hands have measured openings in metres, with 0 closed and approximately .08 fully open.')
    guide = GUIDE.replace('a new squeeze can take up to 8 extra',
                          f'a new squeeze can take up to {PandaSource.squeeze_settle_steps} extra')
    adapter_guide=('Two opposed 7-joint Panda arms. left is native robot0 and right is native robot1. '
                   'Cameras are head, left_wrist, right_wrist. XYZ is in world metres, +z up. '+extra+'\n'+PANDA_API+guide)
    capabilities=dict(arms=list(world.arms),sync=True,depth=False,look=True,grip_measured=not plate,
                      grippers=world.has_gripper,feedback_resolution='native_step',condition='full')
    return loop(controller,'robosuite',instruction,reply,record,program(),adapter_guide,
                40,7200,capabilities,'Panda-seven-joint-full',spawn=spawn)
