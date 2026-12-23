"""Single-episode XPolicyLab adapter. Only the native transport is inherited from X5."""
import json
import os
from threading import Thread
from time import perf_counter
import traceback

from simpleharness.core.worker import send, receive
from simpleharness.adapters.robodojo.robodojo_motion import RoboDojo
from simpleharness.core.episode import run
from tools.robodojo.x5.model import Episode, Model as Transport, OUT, BENCH, encode, log


class AlignedEpisode(Episode):
    def play(self):
        try:
            session = RoboDojo.open(self,BENCH)
            if any('intrinsic_matrix' in view and 'extrinsic_matrix' in view
                   for view in self.obs['vision'].values() if isinstance(view,dict)):
                session.camera_source = 'observation_or_urdf'
            instruction = self.obs['instruction']
            if isinstance(instruction,(tuple,list)):
                instruction = instruction[0]
            description = self.obs['extra_info']['detailed_instruction']
            if not instruction or not description or self.take_action_cnt != [0]:
                raise ValueError('Incomplete initial observation')
            tx = os.fdopen(int(os.environ['SH_TX']),'wb',buffering=0)
            rx = os.fdopen(int(os.environ['SH_RX']),'rb',buffering=0)

            def reply(packet,images,deadline):
                if packet['turn'] == 1:
                    packet.update(description=description,sizes={k:v.shape[:2] for k,v in images.items()})
                log('observations',packet)
                data = [encode(images[n],n,packet['turn']) for n in ('head','left_wrist','right_wrist')]
                send(tx,dict(packet=packet,images=data))
                code = receive(rx,deadline,1<<20)['code']
                log('cells',dict(turn=packet['turn'],code=code))
                return code

            start = perf_counter()
            with tx,rx:
                result = run(session,'robodojo',instruction,reply,lambda x:log('calls',x))
            if not self.is_episode_end():
                self.outputs.put([])
                _, self.verdict = self.inputs.get(timeout=120)
            if result['step'] != self.verdict['step']:
                raise RuntimeError('Native step mismatch')
            result.update(verdict=self.verdict,seconds=round(perf_counter()-start,2),step_limit=self.step_lim)
            (OUT/'policy.json').write_text(json.dumps(result,indent=2))
        except BaseException:
            self.error = traceback.format_exc()
            print(self.error,flush=True)
            self.outputs.put(None)


class Model(Transport):
    def update_obs(self,obs):
        if self.thread is None:
            self.episode = AlignedEpisode(obs)
            self.thread = Thread(target=self.episode.play,daemon=True)
            self.thread.start()
        else:
            self.episode.inputs.put((obs,None))
