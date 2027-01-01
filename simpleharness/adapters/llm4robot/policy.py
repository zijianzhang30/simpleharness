"""LLM4Robot R5 adapter. Native Cartesian commands remain atomic."""
import json
import os
from time import perf_counter

import numpy as np

from simpleharness.adapters.llm4robot import r5
from simpleharness.feedback import Feedback
from simpleharness.feedback.grip import check_opening, check_preview
from simpleharness.perception.inspection import CropQueue, LOOK_GUIDE
from simpleharness.manipulation import Hand
from simpleharness.adapters.llm4robot.r5_dual import prepare, residual
from simpleharness.adapters.llm4robot.r5_kinematics import matrix
from simpleharness.adapters.llm4robot.r5_links import describe_links
from simpleharness.adapters.llm4robot.r5_objects import Tracker
from simpleharness.adapters.llm4robot.r5_pinch import MAX_WIDTH
from simpleharness.adapters.llm4robot.r5_rejections import RejectionHistory, describe
from simpleharness.adapters.llm4robot.r5_sweep import preview_path
from simpleharness.adapters.llm4robot.r5_workspace import shared_summary
from simpleharness.core.episode import loop, plain
from simpleharness.core.skills import digest, load_variant

EXTRA = """
robo.locate(camera,(row,col)) returns a dict. Check ['xyz'] for None before
using a visible point from aligned depth. Use native_hw for camera pixel bounds.
robo.carry(center,separation=None,preview=True) keeps both offsets by default.
robo.release(arm,preview=True) checks support on the other arm.
Use preview=False to execute. Carry needs native sync and two measured possible contacts.
Feedback is available after each native command. Use short strokes.
state[arm]['gap'] is measured in metres. possible_contact alone does not confirm
a grasp. If support_recheck is present, keep the other hand closed, inspect
the images and obtain a new stable reading with a short safe command.
A failed preview uses no motion. Do not execute a two-arm target when sync_available is false.
robo.matches(left,right,limit=8)['candidates'] contains i,j indices and poses per arm.
Use robo.preview(left,right) before executing a match. robo.turn accepts preview=True
or preview=False as an alternative to the native execute keyword.
""" + LOOK_GUIDE


def program():
    if r5.r5_ablation.stage() != 'I':
        raise ValueError('Shared R5 uses the stage I geometry and tracking tools')
    prefix,mark,tail = r5.worker_program().partition('env = dict(robo=robo')
    if not mark:
        raise RuntimeError('Incompatible R5 worker')
    bindings = """
def guarded(name,args,preview):
    if type(preview) is not bool:
        raise ValueError('Use preview=True to check or preview=False to execute')
    if preview:
        return SimpleNamespace(**request(name,*args,True))
    return act(name,*args,False)

def locate(camera,pixel):
    f = robo.observe(camera)
    r,c = pixel
    if (not all(isinstance(v,(int,np.integer)) and not isinstance(v,bool) for v in pixel)
            or not (0 <= r < f.depth.shape[0] and 0 <= c < f.depth.shape[1])):
        raise ValueError('Expected an integer pixel inside the native frame')
    xyz = f.pixel_to_3d(r,c) if np.isfinite(f.depth[r,c]) and f.depth[r,c]>0 else None
    return dict(xyz=xyz,method='depth')

robo.look = lambda camera, *, crop=None, zoom=1, marks=(): request('look', camera, crop, zoom, marks)
robo.locate = locate
robo.carry = lambda center,separation=None,preview=True: guarded('carry',[center,separation],preview)
robo.release = lambda arm,preview=True: guarded('release',[arm],preview)
"""
    return prefix+bindings+mark+tail


class R5:
    def __init__(self,robot,backend,max_decisions,sync):
        self.robot,self.backend = robot,backend
        self.deadline = perf_counter()
        self.max_decisions = max_decisions
        self.source,self.sync = self,sync
        self.cameras = list(backend.cameras)
        self.crops = CropQueue()
        self.goals = {}
        self.feedback = Feedback(track_closure=True)
        self.rejections = RejectionHistory()
        self.geometry = json.loads((r5.R5_DIR/'r5_hand.json').read_bytes())
        self.body = json.loads((r5.R5_DIR/'r5_body.json').read_bytes())
        self.geometry['body'] = self.body
        self.last = r5.public(robot.state())
        if not os.environ.get('R5_OVERVIEW'):
            raise ValueError('Missing checked overview calibration')
        meta = r5.dispatch(robot,'camera_meta',['overview'])
        self.tracker = Tracker(meta,lambda:robot.depth('overview'),lambda:self.last)

    @property
    def step(self):
        return self.last['step']

    @property
    def over(self):
        return self.backend.episode_over() or self.last['decisions'] >= self.max_decisions

    def hands(self):
        hands = {}
        for a,tcp in self.last['tcp'].items():
            opening = self.last['opening'][a]
            goal = self.goals.get(a)
            if opening is not None and not np.isfinite(opening):
                raise ValueError('Invalid measured opening')
            gap = None if opening is None else MAX_WIDTH*max(0.,float(opening))
            hands[a] = Hand(tcp['xyz'],gap,None if goal is None else goal<=.05,measured=gap is not None)
        return hands

    def state(self):
        hands = self.hands()
        state = dict(self.last,sync_available=self.sync,max_decisions=self.max_decisions,
                     remaining=self.max_decisions-self.last['decisions'],**self.feedback.state(hands))
        for a,h in hands.items():
            tcp = self.last['tcp'][a]
            state[a] = dict(tcp,R=matrix(tcp['quat_wxyz']).tolist(),q=self.last['joints_rad'][a],
                            gap=h.gap_m,command=self.goals.get(a))
        return state

    def capture(self):
        self.sizes,data = r5.pictures(self.robot,self.cameras)
        return data

    def append_crops(self, packet, frames):
        if not self.crops.pending:
            return frames
        import base64
        import io
        from PIL import Image
        for image in self.crops.take(packet, self.cameras).values():
            buf = io.BytesIO()
            Image.fromarray(image).save(buf, format='PNG')
            frames.append(base64.b64encode(buf.getvalue()).decode())
        return frames

    def enrich(self,packet,deadline):
        self.deadline = deadline
        packet.update(native_hw=self.sizes,camera_order=self.cameras,sync_available=self.sync,
                      seconds_left=packet['remaining_s'],tracking=self.tracker.latest,
                      shared_workspace=shared_summary(self.last),robot_geometry=describe_links(self.body,self.last))

    def dispatch(self,op,args):
        if self.over:
            raise RuntimeError('Native budget exhausted')
        if op == 'state':
            return self.state()
        if op == 'look':
            def resolve(name):
                if name not in self.cameras:
                    raise ValueError('Unknown camera')
                return self.robot.image(name), dict(camera=name, step=self.step)
            return self.crops.request(resolve, *args)
        if op in ('image','depth','camera_meta'):
            return r5.dispatch(self.robot,op,args)
        if op in ('track_edges','track_grasp','stop_tracking'):
            return self.tracker.register(op,args)
        if op == 'constraint_event':
            return True
        before = self.hands()
        required,preview,rigid = (),False,False
        if op == 'carry':
            center,separation,preview = args
            poses = self.feedback.carry(before,center,separation)
            required,rigid = ('left','right'),separation is None
            op,args = 'sync',[poses[a] for a in required]
        elif op == 'release':
            arm,preview = args
            required = [a for a in before if a != arm]
            op,args = 'gripper',[arm,1.]
        if op not in ('move','sync','gripper'):
            raise ValueError('Unsupported R5 operation')
        check_preview(preview)
        info = None
        if op == 'gripper':
            if args[0] not in before:
                raise ValueError('Expected left or right')
            check_opening(args[1])
        else:
            targets,info = prepare(self.geometry,self.last,op,args,self.sync)
            if info['passed']:
                info['path'] = preview_path(self.body,self.geometry,self.last,targets,op,args)
                if required and not info['path']['clear']:
                    info['passed'] = False
                    info['reasons'].extend(info['path']['warnings'])
            if not info['passed']:
                return dict(status='precheck_failed',ok=False,reached=False,precheck=info,
                            steps_used=0,grip=self.feedback.signals(before),pair_error=None,
                            message=', '.join(info['reasons']),tracking=self.tracker.latest,
                            command_s=0.,remaining_s=max(0.,self.deadline-perf_counter()))
            if op == 'sync':
                args = plain(targets)
        if op == 'gripper':
            self.feedback.guard_opening({args[0]:args[1]},self.goals,before)
        self.feedback.support(before,required)
        if preview:
            return dict(ok=True,precheck=info,requires_support=list(required),
                        steps_used=0,decisions=1)
        start = perf_counter()
        try:
            row = r5.dispatch(self.robot,op,args)
        except Exception:
            if not self.backend.episode_over():
                raise
            return dict(ended=True)
        if self.backend.episode_over():
            self.last = dict(self.last,step=self.step+row['steps_used'])
            return dict(row,ended=True)
        self.last = r5.public(self.robot.state())
        if op=='gripper' and row['status']=='completed':
            self.goals[args[0]] = args[1]
        after = self.hands()
        stop = self.feedback.loss(after,before,required)
        if info is not None:
            error = residual(targets,self.last)
            row.update(precheck=info,pair_error=error)
            if rigid and (error['m']>.018 or error['deg']>8):
                stop = stop or 'relative_pose_drift'
        if not row['ok']:
            stop = stop or row['status']
        row.update(ok=bool(row['ok'] and not stop),stopped=stop,
                   grip=self.feedback.update(self.step,after,before,stop),
                   tracking=self.tracker.after(op,args,row),command_s=round(perf_counter()-start,3),
                   remaining_s=max(0.,self.deadline-perf_counter()))
        rejection = self.rejections.observe(op,args,row)
        if rejection:
            row.update(rejection_context=rejection,message=row['message']+describe(rejection))
        return row


def run_policy(args,toolkit,backend,workspace,prompt,images,deadline):
    if args.model!=r5.MODEL or args.max_decisions not in (60,120) or args.reasoning!='high':
        raise ValueError('Unexpected R5 profile')
    seconds = int(os.environ.get('R5_POLICY_SECONDS','900'))
    if not 1<=seconds<=4800:
        raise ValueError('Invalid R5 policy budget')
    turns = r5.policy_turns()
    skill = load_variant(args.task, os.environ.get('SH_SKILL_MODE', 'none'),
                         os.environ.get('SH_SKILL_VARIANT', 'static'))
    script = program()
    if skill:
        script = skill.worker_program(script)
    skill_fields = {} if skill is None else dict(skill=True, task_skill=skill.receipt())
    ctrl = R5(toolkit.robo,backend,args.max_decisions,args.task=='L3-03')
    guide = r5.r5_ablation.guide('I',r5.BASE_PROMPT)+EXTRA
    guide = guide.replace('40 Cells',f'{turns} Cells').replace('60 motion',f'{args.max_decisions} motion')
    guide = guide.replace('900 seconds',f'{seconds} seconds')
    caps = dict(arms=['left','right'],depth=True,sync=ctrl.sync,grip_measured=True,look=True,
                feedback_resolution='native_command')
    start = perf_counter()
    with os.fdopen(4,'rb',0) as src,os.fdopen(5,'wb',0) as dst,(args.output/'cells.jsonl').open('x') as log:
        def record(row):
            print(json.dumps(plain(row)),file=log,flush=True)

        def reply(packet,frames,end):
            guide = packet.pop('api','')
            if guide and skill:
                guide = skill.prompt(guide)
                skill_fields['guide_sha256'] = digest(guide)
                (args.output/'skill-prompt.txt').write_text(guide)
            record(dict(observation=packet))
            r5.send(dst,dict(packet=plain(packet),images=frames,model=args.model,prompt=guide))
            code = r5.receive(src,end,100000)['code'].strip()
            if code.startswith('```') and code.endswith('```'):
                code = code.partition('\n')[2][:-3]
            (workspace/f"cell_{packet['turn']:03}.py").write_text(code)
            return code

        row = loop(ctrl,'llm4robot',backend.instruction,reply,record,script,guide,turns,seconds,
                   caps,'r5-native',hard_deadline=deadline-15)
    row.update(skill_fields)
    return dict(row,status='finished',runtime='simpleharness',stop_reason=row['reason'],
                policy_turns=turns,max_decisions=args.max_decisions,policy_budget_s=seconds,
                policy_s=perf_counter()-start,cells=row['turns'],general=True,dual_api=True,
                coord_api=True,grip_feedback=True,fitted_overview=True,object_tracking=True,
                ablation='I',zero_shot=skill is None,task_guidance=skill is not None,worker_modules=r5.worker_modules(),
                camera_source='checked_overview_and_native_wrists')
