"""LIBERO-Pro Panda adapter for a dedicated H2 toolkit and its native action ledger."""
from pathlib import Path

import numpy as np

from simpleharness.manipulation import so3
from simpleharness.feedback import Feedback
from simpleharness.manipulation import Hand, xyz
from simpleharness.core.worker import worker
from simpleharness.adapters.llm4robot.r5_kinematics import matrix, quaternion
from simpleharness.core.episode import loop

GUIDE = """Control one Panda arm called 'arm'. Send a Python Cell or FINISH.
np, math, robo, memory and print persist. Images are agentview then wrist.
robo.state()['arm'] provides xyz, quat_wxyz, gap in metres, command and q.
robo.observe(camera).rgb uses zero-based row,column. When depth is available,
robo.locate(camera,(row,col)) returns visible surface xyz in metres or None.
robo.move('arm',xyz,rot=None) keeps orientation or accepts a WXYZ quaternion
when full orientation is enabled. robo.gripper('arm',0) closes and 1 opens.
Inspect result.ok, grip, status and stopped before moving again.
"""


def program():
    source = (Path(__file__).resolve().parents[1]/'llm4robot/worker.py').read_text()
    prefix,mark,tail = source.partition('class Frame:')
    if not mark or 'env = dict(robo=robo' not in tail:
        raise RuntimeError('Unexpected Cell protocol')
    prefix = prefix.replace('from geometry import Camera','').replace('from heightmap import heightmap','')
    return prefix+"""
memory = []
def action(op,*args):
    item = SimpleNamespace(**request(op,*args))
    memory.append(item)
    return item
robo = SimpleNamespace(
    state=lambda:request('state'),
    observe=lambda camera='agentview':SimpleNamespace(rgb=request('image',camera)),
    locate=lambda camera,pixel:request('locate',camera,pixel),
    move=lambda arm,xyz,rot=None:action('move',arm,xyz,rot),
    gripper=lambda arm,opening:action('gripper',arm,opening))
env = dict(robo=robo, np=np, math=math, memory=memory)
"""+tail.split('env = dict(robo=robo, np=np, math=math, memory=memory)',1)[1]


class Panda:
    def __init__(self, toolkit, control_budget):
        self.source = self
        self.robot = toolkit._globals['robo']
        self.ticks = toolkit.robo._backend.env_steps
        self.limit = control_budget
        self.feedback = Feedback()
        self.goal = None
        self.frames = {}
        self.depth = hasattr(self.robot,'pixel_to_3d')
        self.current = self.robot.state()

    @property
    def step(self):
        return int(self.ticks())

    @property
    def over(self):
        return self.current.terminated or self.current.truncated or self.step>=self.limit

    def hands(self):
        s = self.current
        return dict(arm=Hand(s.eef_pos,s.gripper_opening,None if self.goal is None else self.goal==0))

    def state(self):
        s = self.current
        r = so3.measured(s.eef_quat)
        arm = dict(xyz=s.eef_pos,R=r,quat_wxyz=quaternion(r),gap=s.gripper_opening,
                   q=s.joint_pos,command=self.goal)
        return dict(step=self.step,remaining=self.limit-self.step,arm=arm,**self.feedback.state(self.hands()))

    def frame(self,name):
        if name not in ('agentview','wrist'):
            raise ValueError('Unknown camera')
        if name not in self.frames:
            frame = self.robot.observe(name)
            if frame.state.step != self.current.step:
                raise RuntimeError('Camera and robot timestamps disagree')
            self.frames[name] = frame
        return self.frames[name]

    def capture(self):
        return {name:self.frame(name).rgb for name in ('agentview','wrist')}

    def dispatch(self,op,args):
        if op == 'state':
            return self.state()
        if op == 'image':
            return self.frame(args[0]).rgb
        if op == 'locate' and self.depth:
            name,pixel = args
            point = self.robot.pixel_to_3d(self.frame(name).id,pixel)
            return dict(xyz=point,method='depth')
        if op not in ('move','gripper') or not args or args[0]!='arm':
            raise ValueError('Unsupported operation or arm')
        if self.over:
            raise RuntimeError('Episode ended')
        start,before = self.step,self.hands()
        if op == 'move':
            _,point,rotation = args
            pose = list(xyz(point))
            if rotation is not None:
                pose.extend(so3.angles(matrix(rotation)))
            receipt = self.robot.move(pose=pose)
        else:
            _,goal = args
            if goal not in (0,1):
                raise ValueError('Use 0 closed or 1 open')
            receipt = self.robot.gripper(1 if goal==0 else -1)
            if receipt.status == 'commanded':
                self.goal = goal
        self.frames.clear()
        self.current = self.robot.state()
        after = self.hands()
        stop = self.feedback.loss(after,before)
        if not receipt.ok:
            stop = stop or receipt.status
        return dict(ok=bool(receipt.ok and not stop),status=receipt.status,steps_used=self.step-start,
                    stopped=stop,error_m=receipt.error_m,
                    grip=self.feedback.update(self.step,after,before,stop))


def run(toolkit,instruction,reply,record,*,control_budget,turns,seconds,camera_source,spawn=worker):
    ctrl = Panda(toolkit,control_budget)
    caps = dict(arms=['arm'],depth=ctrl.depth,sync=False,grip_measured=True,
                feedback_resolution='native_command')
    result = loop(ctrl,'libero-pro',instruction,reply,record,program(),GUIDE,turns,seconds,
                  caps,'panda-native',spawn=spawn)
    return dict(result,camera_source=camera_source,step_limit=control_budget)


def run_episode(play,host,cell,args,budget,camera_source,binary,*,validate_start,codex_home=None):
    """Enter through tools/run_rgb.py after camera and M3 recorder configuration."""
    import json
    from threading import Event
    from time import perf_counter, monotonic
    from pyrualean.arms import _to_png
    from pyrualean.hosts.common import stop_all
    from pyrualean.libero import LiberoRobot
    from simpleharness.core.codex_stream import CodexPlanner
    from simpleharness.core.retrieval import Retrieval

    kit,daemons = host.boot(cell,args.output,env_only=True,rpent_root=args.rpent_root)
    try:
        card = host.dump_card(kit,cell,args.output)
        validate_start(card)
        robot = LiberoRobot(play._make_backend(host,kit),ledger=play.Ledger(),primitives='no-vla')
        workspace = args.output/'workspace'
        workspace.mkdir(exist_ok=True)
        toolkit = play.ArmToolkit(robot,arm='cells',workspace=workspace,max_turns=args.turns,
                                  images='none',feedback='pure')
        toolkit._retrieval = Retrieval('M1',adaptive=False)
        planner = CodexPlanner('Output one plain Python Cell or FINISH. Follow the supplied API.',
                               workspace,args.model,play._agent_environment(codex_home=codex_home,api_key_env=None),
                               binary=binary)
        try:
            with (args.output/'cells.jsonl').open('x') as log:
                def record(row):
                    print(json.dumps(row,allow_nan=False),file=log,flush=True)

                def reply(packet,images,deadline):
                    toolkit._cell_index = packet['turn']
                    record(dict(observation=packet))
                    snapshot = json.dumps(packet),tuple(_to_png(im) for im in images.values())
                    code = ''.join(planner(snapshot,Event(),monotonic()+deadline-perf_counter()))
                    record(dict(code=code))
                    return code

                result = run(toolkit,card.task_language,reply,record,control_budget=budget,
                             turns=args.turns,seconds=args.seconds,camera_source=camera_source)
        finally:
            planner.close()
        result.update(model=args.model,seed=cell.seed,task=cell.task,suite=cell.suite,
                      success=bool(robot._backend.solved()),status='completed')
        (args.output/'result.json').write_text(json.dumps(result,indent=2))
        return result
    finally:
        stop_all(kit,daemons)
