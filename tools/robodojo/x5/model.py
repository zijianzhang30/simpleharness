"""SimpleHarness X5 policy server for single-episode XPolicyLab jobs."""
import base64
import io
import json
import os
from pathlib import Path
from queue import Empty, Queue
import sys
from threading import Thread
from time import perf_counter
import traceback

from PIL import Image
from XPolicyLab.model_template import ModelTemplate
from simpleharness.core.worker import receive, send
from simpleharness.adapters.robodojo.robodojo_motion import RoboDojo
from tools.x5_episode import run

OUT = Path(os.environ['SH_ROOT'])
BENCH = OUT.parents[1]/'bench'


def log(name, row):
    with (OUT/(name+'.jsonl')).open('a') as stream:
        print(json.dumps(row, allow_nan=False), file=stream)


def encode(image, name, turn):
    buf = io.BytesIO()
    Image.fromarray(image).save(buf, format='PNG')
    (OUT/f'{turn:03d}-{name}.png').write_bytes(buf.getvalue())
    return base64.b64encode(buf.getvalue()).decode()


class Episode:
    """A joint command waits for its corresponding observation or native termination."""
    def __init__(self, first):
        self.inputs, self.outputs = Queue(), Queue()
        self.obs = first
        self.step_lim = int(first['additional_info']['sh_limit'])
        self.take_action_cnt = [int(first['additional_info']['sh_step'])]
        self.verdict = None
        self.error = None

    def get_obs(self):
        return self.obs

    def is_episode_end(self):
        return self.verdict is not None

    def take_action(self, action):
        log('actions', dict(step=self.take_action_cnt[0], action=action))
        self.outputs.put([action])
        self.obs, self.verdict = self.inputs.get(timeout=300)
        self.take_action_cnt[0] = int(self.verdict['step'] if self.verdict else
                                      self.obs['additional_info']['sh_step'])

    def play(self):
        try:
            session = RoboDojo.open(self, BENCH)
            instruction = self.obs['instruction']
            if isinstance(instruction, (tuple, list)):
                instruction = instruction[0]
            description = self.obs['extra_info']['detailed_instruction']
            if not instruction or not description or self.take_action_cnt != [0]:
                raise ValueError('Incomplete initial observation')
            tx = os.fdopen(int(os.environ['SH_TX']), 'wb', buffering=0)
            rx = os.fdopen(int(os.environ['SH_RX']), 'rb', buffering=0)

            def reply(packet, images, deadline):
                if packet['turn'] == 1:
                    packet.update(description=description, sizes={k:list(v.shape[:2]) for k,v in images.items()})
                packet['remaining_s'] = round(deadline-perf_counter(), 2)
                log('observations', packet)
                send(tx, dict(packet=packet, images=[encode(images[n], n, packet['turn'])
                                                    for n in ('head','left_wrist','right_wrist')]))
                code = receive(rx, deadline, 1 << 20)['code']
                log('cells', dict(turn=packet['turn'], code=code))
                return code

            start = perf_counter()
            result = run(session, instruction, reply, replies=100, budget_s=5400)
            if not self.is_episode_end():
                self.outputs.put([])
                _, self.verdict = self.inputs.get(timeout=120)
            if any(k.split('.')[0] == 'hexashell' for k in sys.modules):
                raise RuntimeError('Unexpected policy dependency')
            result.update(verdict=self.verdict, seconds=round(perf_counter()-start,2), skill=False,
                          replies=100, budget_s=5400, step_limit=self.step_lim, depth=False,
                          camera_source='benchmark_config_and_urdf')
            if result['step'] != self.verdict['step']:
                raise RuntimeError('Native step mismatch')
            (OUT/'policy.json').write_text(json.dumps(result, indent=2))
        except BaseException:
            self.error = traceback.format_exc()
            print(self.error, flush=True)
            self.outputs.put(None)


class Model(ModelTemplate):
    def __init__(self, deploy_cfg):
        super().__init__()
        self.thread = None

    def reset(self):
        if self.thread is not None:
            raise RuntimeError('One episode per policy process')

    def update_obs(self, obs):
        if self.thread is None:
            self.episode = Episode(obs)
            self.thread = Thread(target=self.episode.play, daemon=True)
            self.thread.start()
        else:
            self.episode.inputs.put((obs, None))

    def get_action(self):
        try:
            commands = self.episode.outputs.get(timeout=10)
        except Empty:
            return 'pending'
        if commands is None:
            raise RuntimeError(self.episode.error)
        return commands

    def on_trial_end(self, result=None):
        self.episode.inputs.put((None, result))
        self.thread.join(timeout=25)
        if self.thread.is_alive() or self.episode.error:
            raise RuntimeError(self.episode.error or 'Missing policy receipt')
        return True
