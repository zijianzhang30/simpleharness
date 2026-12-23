"""XPolicyLab policy. The motion bridge runs on the host, Cells in an offline container."""
import base64
import io
import json
import os
import traceback
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
from XPolicyLab.model_template import ModelTemplate
from hexashell.kernel.host import CallFailed, Stop
from hexashell.motion.ik import speed_named
from hexashell.robot.host import RobotHost
from hexashell.state import CAMERAS, parse_obs
from hexashell.xpl.adapter import PolicyHost
from simpleharness.manipulation import translate
from simpleharness.adapters.observation_adapters import dojo_camera, dojo_hands
from simpleharness.core.worker import worker, receive, send

OUT = Path(os.environ['SH_ROOT'])
ROOT = OUT.parents[3]


def log(file, row):
    with (OUT/(file+'.jsonl')).open('a') as f:
        print(json.dumps(row, default=lambda a: np.asarray(a).tolist()),file=f)


def png(rgb, turn, cam):
    buf=io.BytesIO()
    Image.fromarray(rgb).save(buf,format='PNG')
    (OUT/f'{turn:03d}-{cam}.png').write_bytes(buf.getvalue())
    return base64.b64encode(buf.getvalue()).decode()


def state(bot):
    status=bot.dispatch('state',(),{})
    return dict(step=status.step,limit=status.step_limit,remaining=bot.snap.steps_left,
                arms={a:dict(xyz=s.at,angles=s.angles,command=s.gripper,home_distance=s.home_dist_m,
                             home_angle=s.home_turn_deg,joints=s.joints) for a,s in status.arms.items()})


def execute(bot,proc,code,end):
    send(proc.stdin,code)
    while not bot.over():
        req=receive(proc.stdout,end,1<<20)
        op=req['op']
        if op=='done':
            return req['output'][-5000:]
        try:
            args=req['args']
            if op=='image':
                rgb=bot.dispatch('image',tuple(args),{})
                send(proc.stdin,dict(array=base64.b64encode(rgb.tobytes()).decode(),shape=rgb.shape))
                continue
            if op=='camera':
                c=dojo_camera(bot.dispatch('camera',tuple(args),{}))
                val=dict(k=c.intrinsics.tolist(),pose=c.camera_to_world.tolist())
            elif op=='state':
                val=state(bot)
            elif op in ('goto','gripper','home','wait','both','carry'):
                a,kw=args
                if op=='carry':
                    targets=translate(dojo_hands(bot.dispatch('state',(),{})),*a)
                    a,kw=[],dict(together=True,**{k:dict(xyz=v,gentle=True) for k,v in targets.items()})
                action=bot.dispatch('both' if op=='carry' else op,tuple(a),kw)
                val=dict(message=str(action),state=state(bot),reached=getattr(action,'reached',None))
                log('calls',dict(op=op,args=args,value=val))
            else:
                raise ValueError('Unsupported robot call')
            send(proc.stdin,dict(value=val))
        except (CallFailed,ValueError,TypeError,IndexError,KeyError) as e:
            log('calls',dict(op=op,error=str(e)[:600]))
            send(proc.stdin,dict(error=str(e)[:600]))
    return ''


def play(bridge,info):
    seq,obs=bridge.latest()
    first=parse_obs(obs,seq)
    assert first.detailed_instruction and first.step_limit and int(info['layout'])==int(os.environ['SH_LAYOUT']),info
    bot=RobotHost(bridge,first,speed=speed_named('v2'),two_hands=True,
                  on_step=lambda n,o,a:log('actions',dict(seq=n,action=a)))
    geometry=(ROOT/'simpleharness/perception/geometry.py').read_text()
    program=("import types, sys\nm=sys.modules['geometry']=types.ModuleType('geometry')\n"
             +f"exec({geometry!r},m.__dict__)\n"+(ROOT/'tools/robodojo/worker.py').read_text())
    proc=worker(program)
    rx=os.fdopen(int(os.environ['SH_RX']),'rb',buffering=0)
    tx=os.fdopen(int(os.environ['SH_TX']),'wb',buffering=0)
    try:
        send(proc.stdin,"print('ready')")
        assert receive(proc.stdout,perf_counter()+30,4096)['output']=='ready\n'
        start=perf_counter()
        end=start+5400
        output=''
        reason='reply_limit'
        turns=0
        try:
            for turn in range(1,101):
                packet=dict(turn=turn,instruction=first.instruction,state=state(bot),output=output,
                            remaining_s=round(end-perf_counter(),2))
                if turn==1:
                    packet.update(description=first.detailed_instruction,
                                  sizes={k:list(v.shape[:2]) for k,v in first.images.items()})
                log('observations',packet)
                send(tx,dict(packet=packet,images=[png(bot.snap.images[c],turn,c) for c in CAMERAS]))
                code=receive(rx,end,1<<20)['code']
                log('cells',dict(turn=turn,code=code))
                turns=turn
                if code.strip()=='FINISH':
                    reason='finish'
                    break
                output=execute(bot,proc,code,end)
                if bot.over():
                    reason='native_end'
                    break
        except Stop:
            reason='native_end'
        except TimeoutError:
            reason='time_limit'
        bridge.finish()
        verdict=bridge.wait_verdict(60)
        r=dict(turns=turns,reason=reason,verdict=verdict,seconds=round(perf_counter()-start,2),
               skill=False,replies=100,budget_s=5400,step_limit=first.step_limit,depth=False)
        (OUT/'policy.json').write_text(json.dumps(r))
    finally:
        proc.stdin.close()
        proc.wait(timeout=12)


class Host(PolicyHost):
    def _episode(self,bridge,info):
        try:
            play(bridge,info)
        except Exception:
            traceback.print_exc()
        finally:
            bridge.finish()


class Model(ModelTemplate):
    def __init__(self,deploy_cfg):
        super().__init__()
        self.model=Host(dict(deploy_cfg))

    def reset(self):
        return self.model.reset()

    def update_obs(self,obs):
        return self.model.update_obs(obs)

    def get_action(self):
        return self.model.get_action()

    def on_trial_end(self,result=None):
        return self.model.on_trial_end(result)

    def update_obs_batch(self,obs_list):
        raise NotImplementedError

    def get_action_batch(self,env_idx_list=None):
        raise NotImplementedError
