"""Single-episode RoboTwin policy host. Use the same learn split and RGB stream."""
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from simpleharness.core.worker import receive, send
from simpleharness.manipulation.x5 import ARMS
from simpleharness.adapters.robotwin.observations import CAMS, cameras_from_capture
from simpleharness.core.episode import run, LIMITS
from simpleharness.adapters.robotwin.ablation import condition


class TwinSource:
    def __init__(self, sim, log):
        self.sim, self.log = sim, log
        self.env = SimpleNamespace(step_lim=int(sim.status()['horizon']))

    @property
    def step(self):
        return self.sim.step

    @property
    def over(self):
        return self.sim.over

    def proprio(self):
        s = self.sim.proprio()
        self.opening = {a:float(s[a]['gripper']) for a in ARMS}
        if not all(np.isfinite(v) for v in self.opening.values()):
            raise ValueError('Invalid measured opening')
        return ({a:s[a]['joints'] for a in ARMS},
                {a:s[a]['grip_command'] for a in ARMS},
                {a:max(0.,.11*self.opening[a]-.02) for a in ARMS})

    def capture(self):
        cap = self.sim.observe(depth=False,robot_mask=False)
        if cap['depth'] or cap['robot']:
            raise RuntimeError('Expected RGB only')
        return cap['images'], cameras_from_capture(cap)

    def _read(self):
        return (*self.proprio(), *self.capture())

    def _send(self, plan, i):
        target = np.concatenate([np.r_[plan.joints[a][i],plan.commands[a][i]] for a in ARMS])
        self.sim.act(target.tolist())
        self.log('actions',dict(step=self.step,target=target.tolist()))


def main(task,seed,tag):
    from hexashell.benches.robotwin.sim import TwinSim, P
    from hexashell.benches.robotwin.rig import ROBOTWIN
    from hexashell.motion.chain import ArmChain
    from tools.robotwin.host import image, log
    seed = int(seed)
    if seed not in P.seeds(task,'learn') or P.instruction_kind(seed) != 'seen':
        raise ValueError('Unexpected split')
    if (P.REPLIES,P.EPISODE_S) != LIMITS['robotwin']:
        raise ValueError('Budget mismatch')
    tx,rx = os.fdopen(5,'wb',buffering=0),os.fdopen(4,'rb',buffering=0)
    group = condition(Path.cwd().parents[1].name)
    def reply(packet,images,deadline):
        if packet['turn']==1:
            # Hash the actual initial public observation. Neither API nor timing belongs in it.
            start = {key:packet[key] for key in ('instruction','state')}
            start['rgb'] = [hashlib.sha256(images[c].tobytes()).hexdigest() for c in CAMS]
            meta['initial_sha256'] = hashlib.sha256(json.dumps(start,sort_keys=True).encode()).hexdigest()
            Path('initial.json').write_text(json.dumps(start,indent=2))
        log('observations',packet)
        data = [image(images[c],f"{packet['turn']:02d}-{c}") for c in packet.get('image_order', CAMS)]
        send(tx,dict(packet=packet,images=data))
        code = receive(rx,deadline,1<<20)['code']
        log('cells',dict(turn=packet['turn'],code=code))
        return code

    sim = TwinSim(str(Path.cwd()/'scratch'))
    try:
        facts = sim.open(task,seed)
        for a,r in sim.proprio().items():
            chain = ArmChain.for_arm(a,ROBOTWIN)
            if not np.allclose(chain.flange(r['joints']),r['flange'],atol=.002):
                raise RuntimeError('URDF check failed')
        meta = dict(facts,tag=tag,gpu=os.environ['CUDA_VISIBLE_DEVICES'],depth=False,skill=False,
                    split='learn',scene='demo_randomized',feedback=True,coordination=group,
                    simulator_sha256=hashlib.sha256(Path(sys.modules[TwinSim.__module__].__file__).read_bytes()).hexdigest())
        Path('settings.json').write_text(json.dumps(meta,indent=2))
        start = perf_counter()
        row = run(TwinSource(sim,log),'robotwin',sim.instruction,reply,lambda x:log('calls',x),condition=group)
        if row['reason'] == 'native_end':
            row['reason'] = 'native_success' if sim.success else 'step_limit'
        result = {**meta,**row,**sim.status(),'seconds':round(perf_counter()-start,2)}
        Path('result.json').write_text(json.dumps(result,indent=2))
        send(tx,dict(result=result))
    finally:
        sim.close()


if __name__ == '__main__':
    main(*sys.argv[1:])
