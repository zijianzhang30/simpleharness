"""Exercise the installed IK and isolated worker using recorded starts and ideal joint echo.

No model client, no native simulator, no physics and no scoring. Only fixed Cells run.
"""
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

from simpleharness.adapters.robodojo.robodojo_motion import RoboDojo
from simpleharness.manipulation.x5 import ARMS
from simpleharness.adapters.robotwin.observations import CAMS
from simpleharness.core.episode import run
from simpleharness.adapters.robotwin.policy import TwinSource


class Echo:
    def __init__(self, directory, digits):
        with (directory/'observations.jsonl').open() as f:
            self.start = json.loads(next(f))['state']
        self.step_lim = self.start['remaining']
        self.q = {a:np.asarray(self.start[a]['q']) for a in ARMS}
        self.rgb = {a:np.asarray(Image.open(directory/f"{1:0{digits}d}-{a}.png")) for a in CAMS}
        self.take_action_cnt = [0]
        self.step = 0
        self.over = False

    def is_episode_end(self):
        return False

    def get_obs(self):
        state = {}
        for a in ARMS:
            state[a+'_arm_joint_state'] = self.q[a]
            state[a+'_ee_joint_state'] = [1.]
        return dict(state=state,vision={'cam_'+k:dict(color=v) for k,v in self.rgb.items()})

    def take_action(self, action):
        for a in ARMS:
            self.q[a] = np.asarray(action[a+'_arm_joint_state'])
        self.take_action_cnt[0] += 1

    def status(self):
        return dict(horizon=self.step_lim)

    def proprio(self):
        return {a:dict(joints=self.q[a],gripper=self.start[a]['opening'],grip_command=1.) for a in ARMS}

    def act(self, action):
        assert len(action) == 14
        self.q = dict(left=np.asarray(action[:6]),right=np.asarray(action[7:13]))
        self.step += 1

    def observe(self,depth,robot_mask):
        assert not depth and not robot_mask
        # Old Twin logs contain no camera poses. Use the synthetic optics fixture only.
        pose = np.eye(4)
        pose[2,3] = 1.4
        cams = {a:dict(center=(160.,120.),focal=300.,focal_y=300.,pose=pose) for a in CAMS}
        return dict(images=self.rgb,cameras=cams,depth={},robot={})


CELL = """
l,r = ([-.358,-.085,.91],0.),([.212,-.158,.91],0.)
assert robo.observe().rgb.ndim == 3
p = robo.pair()
assert p.check(l,r).passed
assert robo.matches([l],[r])['count'] == 1
if robo.state()['head_source'] == 'benchmark_config_and_urdf':
    alt = robo.approaches({'left':([-.382,-.095,.815],0.),'right':([.305,-.225,.815],0.)})
    assert alt['count'] > 0
assert robo.state()['step'] == 0
m = robo.dual(l,r)
assert m.ok and m.steps_used == memory[-1].steps_used
s = robo.state()
t = robo.turn('left',s['left']['xyz'],[0,0,1],5)
assert t.radial_m < .004 and t.steps > 0
assert robo.carry([-.073,-.1215,.92]).steps > 0
assert robo.state()['step'] == m.steps_used
print('checked')
"""


def check(name,folder):
    env = Echo(folder,3 if name=='robodojo' else 2)
    log = []
    if name == 'robodojo':
        source = RoboDojo.open(env,folder.parents[1]/'bench')
    else:
        source = TwinSource(env,lambda *args:None)

    def reply(packet,images,deadline):
        assert set(images) == set(CAMS)
        if packet['turn'] == 1:
            for a in ARMS:
                np.testing.assert_allclose(packet['state'][a]['xyz'],env.start[a]['xyz'],atol=.0002)
            return CELL
        assert packet['output'] == 'checked\n', (packet['output'],log[-1:])
        return 'FINISH'

    result = run(source,name,'offline echo check',reply,log.append)
    assert result['reason']=='finish' and result['motion']=='hexashell-v2'
    assert result['step'] == log[0]['value']['steps']
    print(name,'echo',result['step'],'steps, preview and worker checks OK',flush=True)


if __name__ == '__main__':
    check('robodojo',Path(sys.argv[1]))
    check('robotwin',Path(sys.argv[2]))
