"""LIBERO-Pro Panda adapter for a dedicated H2 toolkit and its native action ledger."""
import hashlib
from pathlib import Path

import numpy as np

from simpleharness.manipulation import so3
from simpleharness.manipulation import contact
from simpleharness.manipulation.trajectory import motion_budget_hint
from simpleharness.feedback import Feedback
from simpleharness.feedback.progress import PANDA_OPEN_GAP
from simpleharness.manipulation import Hand, xyz
from simpleharness.core.worker import worker
from simpleharness.adapters.llm4robot.r5_kinematics import matrix, quaternion
from simpleharness.core.episode import loop, plain
from . import placement_guard, precision
from simpleharness.perception.inspection import CropQueue
from simpleharness.perception.compartments import check_region

GUIDE = """Control one Panda arm called 'arm'. Send a Python Cell or FINISH.
LIBERO stops automatically on success. If you receive a new turn, at least
one condition is still unmet. FINISH abandons the attempt. Use it only when
no safe, useful correction fits the remaining budget. Check every clause together.
Identify similar objects from markings and shape before picking. Remember
their initial positions when the instruction uses a relative description.
For 'on', check support and centering. For 'in', check the rim and walls.
For 'beside', check both the side and the offset along the other axis.
When placement looks close, measure the error before moving anything else.
np, math, robo and print persist. memory is a list of actions. Use variables for notes.
Camera names and image order are 'agentview' then 'wrist'.
robo.state()['arm'] provides xyz, quat_wxyz, gap in metres, command and q.
robo.observe(camera).rgb uses zero-based row,column. When depth is available,
p = robo.locate(camera,(row,col)) returns a dict. Check p['xyz'] for None
before using this visible surface point in world metres. p['method'] is 'depth'.
robo.move('arm',xyz,rot=None) keeps orientation or accepts a WXYZ quaternion
when full orientation is enabled. robo.gripper('arm',0) closes and 1 opens.
Inspect result.ok, grip, status and stopped before moving again.
"""

REVIEW = """Gripper accepts opening fractions in [0,1], rounded to tenths (about 8 mm each).
Inspect gap_m, gap_delta_m and grip. Partial opening is for clearance or release
on a support. Only full close can indicate possible contact. Check a short lift
visually before carrying. If stalled, compare both new views to the last target.
Check support before retreating. Change contact point or approach, avoid pushing
harder against a stop. Reserve steps to disengage and finish all clauses.
Before picking, locate the target relative to its own boundaries and dividers
using depth at several pixels. Check front/back in the object's frame.
After placing, clear the view and check actual placement and closure before FINISH.
"""


LAYOUT_GUIDE = """For rectangular containers measure BEFORE placing or occluding them.
L=robo.compartments(camera,(top,left,bottom,right)) fits an upright container
in a tight pixel crop including all rims (bottom/right exclusive). Print L.
L['openings'] lists candidate center_xy_m, approximate rim_pixel_rc, span_uv_m
between walls along axes_uv and visible wall_z_m in -u,+u,-v,+v order.
aligned_pairs lists opening indices separated by a shared divider in increasing
u or v order. For front/back compare the pair along that direction. Infer the
object's front from the views. Confirm clearance and height independently.
After placing in a stationary container, check pixels ON the object with
robo.check_region(L['id'],opening_index,camera,(row,col)). Index is zero-based.
outside_xy flags a mismatch. inside_xy checks one point only. Recheck in both
views before FINISH. Refit if the container moves. These calls never move the arm.
"""


CONTACT_GUIDE = """For sliding or hinged fixtures, plan clearance, insertion, withdrawal and
closure before picking. Reserve control steps for closing. Use the original
views to find the opening, handle and fixed end. Check if a door is already
open before manipulating it. Keep the payload clear of rims and door sweep.
robo.panel(camera,(top,left,bottom,right)) fits a visible vertical face in a
tight depth crop. Inspect ends_xy_m, center_xy_m, z_range_m and camera-facing
normal_xy. These are visible limits. Infer the hinge from the fixed support.
Re-measure the same face after contact to check displacement or angle.
robo.preview(xyz,rot=None) checks endpoint IK and nominal steps, not collision.
Use ordinary moves in clear space. Approach the outside of a panel away from
its hinge, then push with the fingers clear of gaps. From current hand position:
robo.slide(delta,speed=.6) translates along a world XYZ vector (0.02-0.20 m).
robo.swing(hinge_xy,degrees,speed=.6) sweeps around world Z, positive CCW from
above. Hand attitude stays fixed. Use short sweeps for pushing, avoid twisting
a grasped handle. Both accept preview=True. Check path and support first.
After a stall use recovery.advance_m and new images. Re-measure before retry.
If retreat_xyz is available, robo.retreat(preview=True) checks a short reverse
stroke. robo.retreat() executes it only if requested. Check clearance first.
These tools keep the gripper command. Never force a jam or close on a payload.
"""


def program(with_layout=False, with_contact=False, with_precision=False, with_protection=False):
    source = (Path(__file__).resolve().parents[1]/'llm4robot/worker.py').read_text()
    prefix,mark,tail = source.partition('class Frame:')
    if not mark or 'env = dict(robo=robo' not in tail:
        raise RuntimeError('Unexpected Cell protocol')
    prefix = prefix.replace('from geometry import Camera','').replace('from heightmap import heightmap','')
    layout_api = """
robo.compartments=lambda camera,box:request('compartments',camera,box)
robo.check_region=lambda layout_id,opening,camera,pixel:request('check_region',layout_id,opening,camera,pixel)
""" if with_layout else ''
    if with_contact:
        layout_api += """
def contact_motion(kind, point, rotation, speed, preview):
    if type(preview) is not bool:
        raise ValueError('preview must be a boolean')
    if preview:
        return SimpleNamespace(**request('preview','arm',point,rotation,kind,speed))
    return action('move','arm',point,rotation,kind,speed)
robo.panel=lambda camera,box:request('panel',camera,box)
robo.preview=lambda xyz,rot=None:contact_motion('move',xyz,rot,1.,True)
robo.slide=lambda delta,speed=.6,preview=False:contact_motion('slide',delta,None,speed,preview)
robo.swing=lambda hinge_xy,degrees,speed=.6,preview=False:contact_motion('swing',hinge_xy,degrees,speed,preview)
robo.retreat=lambda preview=False:contact_motion('retreat',None,None,.5,preview)
"""
    if with_precision:
        layout_api += precision.API
    if with_protection:
        layout_api += placement_guard.API
    exports = "env['look'] = look\n" if with_precision else ""
    guard = "if item.steps_used: " if with_precision else ""
    return prefix+"""
memory = []
def action(op,*args):
    item = SimpleNamespace(**request(op,*args))
    """+guard+"""memory.append(item)
    return item
robo = SimpleNamespace(
    state=lambda:request('state'),
    observe=lambda camera='agentview':SimpleNamespace(rgb=request('image',camera)),
    locate=lambda camera,pixel:request('locate',camera,pixel),
    move=lambda arm,xyz,rot=None:action('move',arm,xyz,rot),
    gripper=lambda arm,opening:action('gripper',arm,opening))"""+layout_api+"""
env = dict(robo=robo, np=np, math=math, memory=memory)
"""+exports+tail.split('env = dict(robo=robo, np=np, math=math, memory=memory)',1)[1]


class Panda:
    def __init__(self, toolkit, control_budget, *, review_actions=False, contact_motion=False,
                 precision_motion=False, protect_placements=False):
        self.source = self
        self.robot = toolkit._globals['robo']
        self.ticks = toolkit.robo._backend.env_steps
        self.limit = control_budget
        self.feedback = Feedback()
        self.goal = None
        self.open_confirmed_at = None
        self.frames = {}
        self.depth = hasattr(self.robot,'pixel_to_3d')
        self.current = self.robot.state()
        self.review = review_actions
        self.aperture = toolkit._set_aperture if review_actions else None
        self.empty_close = False
        self.recovery = None
        self.paused = False
        self.review_step = None
        self.crops = CropQueue()
        self.view_info = {}
        self.layout = getattr(toolkit, '_compartments', None) if self.review and self.depth else None
        self.layouts = {}
        self.region_check = None
        self.preview = None
        if contact_motion:
            if not self.layout:
                raise ValueError('Contact motion requires action review and calibrated depth')
            self.preview = toolkit._contact_preview
            self.panel = toolkit._panel
        if precision_motion and not self.preview:
            raise ValueError('Precision motion requires contact motion')
        if precision_motion:
            self.measure = toolkit._measure
        self.paired = precision.PairedFeedback(toolkit._globals['memory']) if precision_motion else None
        self.carry_preview = precision.CarryPreview.from_toolkit(toolkit) if precision_motion else None
        if protect_placements and not precision_motion:
            raise ValueError('Placement protection requires calibrated precision motion')
        self.placements = placement_guard.PlacementGuard() if protect_placements else None

    def enrich(self, packet, deadline):
        # Called only after the new camera pair has been captured.
        self.paused = False
        if self.paired:
            self.paired.enrich(packet)
            packet.update(self.view_info)
            self.view_info = {}
        if self.recovery:
            packet['recovery'] = self.recovery
        if self.placements and self.placements.regions:
            packet['protected_region_ids'] = list(self.placements.regions)
        if self.region_check and self.region_check['step'] == self.step:
            packet['last_region_check'] = self.region_check
        if self.review_step == self.step:
            packet['visual_check'] = (
                'The episode is still active. Success would have stopped it automatically. '
                'Find an unmet condition using current images. Check identity, support, '
                'alignment, clearance, closure and switch state as applicable. '
                'If safe, use the remaining budget to correct the most likely mismatch. '
                'FINISH concedes this attempt.')
            if self.paired:
                packet['visual_check'] += (
                    ' Use only the reference views listed in image_order. '
                    'Could a requested item still be at its source? Check markings on similar items. '
                    'Depth alone cannot identify them. Verify support, release and all relations. '
                    'Compare robo.measure crops or locate the object and target edges. '
                    'If a goal is unmet, correct it when safe within remaining steps.')
            if self.layouts:
                packet['visual_check'] += ' Verify the placed object against the chosen pre-placement opening with robo.check_region.'

    @property
    def step(self):
        return int(self.ticks())

    @property
    def over(self):
        return self.current.terminated or self.current.truncated or self.step>=self.limit

    def hands(self):
        s = self.current
        squeezing = None if self.goal is None else self.goal==0
        # A fixture can force an empty fist apart during a push. Only a new
        # gripper command can establish contact after a confirmed empty close.
        if self.review and (self.goal not in (0,1) or (squeezing and s.gripper_opening >= .070)
                            or (self.empty_close and s.gripper_opening > self.feedback.empty_m)):
            squeezing = None
        return dict(arm=Hand(s.eef_pos,s.gripper_opening,squeezing))

    def state(self):
        s = self.current
        r = so3.measured(s.eef_quat)
        arm = dict(xyz=s.eef_pos,R=r,quat_wxyz=quaternion(r),gap=s.gripper_opening,
                   q=s.joint_pos,command=self.goal)
        if self.paired:
            arm.update(pose6=s.pose6, approach_axis=r[:,2], jaw_axis=r[:,1])
        return dict(step=self.step,remaining=self.limit-self.step,arm=arm,**self.feedback.state(self.hands()))

    def frame(self,name):
        if name not in ('agentview','wrist'):
            raise ValueError('Unknown camera. Use agentview or wrist')
        if name not in self.frames:
            frame = self.robot.observe(name)
            if frame.state.step != self.current.step:
                raise RuntimeError('Camera and robot timestamps disagree')
            self.frames[name] = frame
        return self.frames[name]

    def capture(self):
        images = {name:self.frame(name).rgb for name in ('agentview','wrist')}
        if self.paired:
            self.paired.capture(self.frame('agentview'),self.frame('wrist'),images)
            self.paired.finish.observe(self.step, images['agentview'])
            if self.paired.review_request == 'compare':
                images.update(self.paired.finish.references(self.step))
            elif self.paired.review_request == 'inspect':
                images.update(self.paired.wrist_references(self.step))
            self.view_info = dict(frame_ids={name:f.id for name,f in self.frames.items()})
            images.update(self.crops.take(self.view_info, images))
            if len(images) > 2:
                self.view_info['image_order'] = list(images)
        return images

    def resolve_view(self, source):
        if isinstance(source, str):
            frame = self.frame(source)
        elif type(source) is int and source >= 0:
            try:
                frame = self.paired.read(frame=source)
            except KeyError:
                raise ValueError('Unknown frame ID in this episode') from None
        else:
            raise ValueError('Use a camera name or saved frame ID')
        return frame.rgb, dict(frame_id=frame.id, camera=frame.camera, step=frame.state.step)

    def motion_path(self, args):
        if self.paired and len(args) == 6:
            return precision.path(self.current,args)
        if len(args) == 3:
            _, point, rotation = args
            kind, speed = 'move', 1.
        elif self.preview and len(args) == 5:
            _, point, rotation, kind, speed = args
        else:
            raise ValueError('Unsupported motion arguments')
        if type(speed) not in (float, int) or not .1 <= speed <= 1:
            raise ValueError('Speed must be a ratio in [0.1, 1]')
        if kind == 'slide':
            path = contact.slide(self.current.eef_pos, point)
        elif kind == 'swing':
            path = contact.swing(self.current.eef_pos, point, rotation)
        elif kind == 'retreat':
            target = (self.recovery or {}).get('retreat_xyz')
            if target is None or self.recovery['step'] != self.step:
                raise ValueError('No current straight retreat. Inspect and replan')
            path = [target]
        elif kind == 'move':
            pose = list(xyz(point))
            if rotation is not None:
                pose.extend(so3.angles(matrix(rotation)))
            path = [pose]
        else:
            raise ValueError('Unsupported motion type')
        return path, kind, speed

    def retry_blocked(self, path):
        if self.paired and self.paired.blocked(self.current, path):
            return True
        return bool(self.recovery and self.recovery.get('repeat_blocked')
                    and np.linalg.norm(np.subtract(path[-1][:3], self.recovery['target'])) < .005)

    def dispatch(self,op,args):
        if op == 'state':
            return self.state()
        if op == 'image':
            return self.frame(args[0]).rgb
        if op == 'estimate_steps' and self.paired:
            return precision.estimate_steps(self.current, self.limit-self.step, *args)
        if op == 'frame_id' and self.paired:
            return self.frame(args[0]).id
        if op == 'look' and self.paired:
            return self.crops.request(self.resolve_view, *args)
        if op == 'measure' and self.paired:
            camera, box, band = args
            region = self.measure(self.frame(camera).id, box, z_band=band)
            data = dict(step=self.step, camera=camera, box=box, z_band=band)
            if region is None:
                return dict(data, status='insufficient_evidence', count=0)
            self.paired.finish.measured_at = self.step
            return dict(data, status='measured', count=len(region.points),
                        center_xyz=region.center, size_xyz=region.size, yaw_rad=region.yaw)
        if op == 'protect' and self.placements:
            camera, box, band = args
            if band is None:
                raise ValueError('Use a world Z band around the stationary object')
            region = self.measure(self.frame(camera).id, box, z_band=band)
            return self.placements.add(region, self.step)
        if op == 'unprotect' and self.placements:
            return self.placements.remove(args[0])
        if op == 'panel' and self.preview:
            camera, box = args
            return dict(self.panel(self.frame(camera).id, box), step=self.step, camera=camera)
        if op == 'preview' and self.preview and args and args[0]=='arm':
            path, kind, speed = self.motion_path(args)
            if self.paired:
                if self.retry_blocked(path):
                    return dict(ok=False, status='repeated_stall', kind=kind, path=path)
                limit = precision.planar_limit(self.current.eef_pos, path)
                if limit:
                    return dict(limit, kind=kind, path=path)
            if self.placements and (conflict := self.placements.conflict(self.current, path)):
                return dict(conflict, ok=False, kind=kind, path=path)
            fine = self.paired and precision.fine_delta(self.current, path, kind) is not None
            options = {'relative':True} if kind=='delta' or fine else {}
            result = dict(self.preview(path,speed,**options), kind=kind, path=path)
            if result['ok'] and self.carry_preview is not None:
                carry = self.carry_preview.inspect(self.current, path, kind)
                if carry is not None:
                    result['carry'] = carry
            return result
        if op == 'locate' and self.depth:
            name,pixel = args
            point = self.robot.pixel_to_3d(self.frame(name).id,pixel)
            if self.paired and point is not None:
                self.paired.finish.sample(self.step, name, pixel)
            return dict(xyz=point,method='depth')
        if op == 'compartments' and self.layout:
            camera, box = args
            result = self.layout(self.frame(camera).id, box)
            if not result['openings']:
                return dict(result, id=None)
            key = len(self.layouts)
            self.layouts[key] = dict(result, id=key, camera=camera, step=self.step)
            return self.layouts[key]
        if op == 'check_region' and self.layout:
            key, opening, camera, pixel = args
            if type(key) is not int or key not in self.layouts:
                raise ValueError('Use a valid layout id from this episode')
            layout = self.layouts[key]
            point = self.robot.pixel_to_3d(self.frame(camera).id, pixel)
            check = check_region(layout, opening, point)
            self.region_check = dict(check, layout_id=key, layout_step=layout['step'],
                                     opening=opening, camera=camera, pixel_rc=pixel, step=self.step)
            if self.paired and point is not None:
                self.paired.finish.sample(self.step, camera, pixel)
                walls = layout['openings'][opening]['wall_z_m']
                self.region_check.update(point_z_m=round(point[2],4),
                    above_walls_m=[round(point[2]-z,4) for z in walls])
            return self.region_check
        if op not in ('move','gripper') or not args or args[0]!='arm':
            raise ValueError('Unsupported operation or arm')
        if self.over:
            raise RuntimeError('Episode ended')
        if self.paused:
            raise ValueError('Action paused. Review both new views in the next Cell')
        start,before = self.step,self.hands()
        options = {}
        path = None
        if op == 'move':
            path, kind, speed = self.motion_path(args)
            pose = path[-1]
            fine = precision.fine_delta(self.current, path, kind) if self.paired else None
            if self.retry_blocked(path):
                raise ValueError('Repeated stall along this direction. Inspect clearance and change approach or retreat')
            if self.paired:
                limit = precision.planar_limit(self.current.eef_pos, path)
                if limit:
                    raise ValueError(f'No motion sent. Check clearance and preview separate moves. {limit}')
            if self.placements and (conflict := self.placements.conflict(self.current, path)):
                return dict(conflict, ok=False, steps_used=0, stopped=conflict['status'],
                            grip=self.feedback.signals(before), control_steps_left=self.limit-start)
            if kind in ('slide','swing','retreat'):
                checked = self.preview(path, speed, relative=True) if fine is not None else self.preview(path, speed)
                if not checked['ok']:
                    raise ValueError(f'No motion sent. {checked}')
                options.update(speed=speed, via=path[:-1])
            if fine is not None:
                receipt = self.robot.move(delta=fine, speed=speed)
            elif kind == 'delta':
                # Preserve the native tolerance and hand-frame rotation semantics.
                receipt = self.robot.move(delta=args[1], speed=speed)
            elif kind in ('xyz','pose'):
                receipt = self.robot.move(pose=pose, speed=speed, via=path[:-1])
            else:
                receipt = self.robot.move(pose=pose, **options)
        else:
            _,goal = args
            if self.review:
                # Reuse only a confirmed, fully open hand at the identical recorded
                # state. Never coalesce a squeeze, partial release or timed-out command.
                if (self.paired and type(goal) in (int, float) and goal == 1
                        and self.open_confirmed_at == start and self.goal == 1
                        and self.current.gripper_opening >= PANDA_OPEN_GAP
                        and self.robot.state() == self.current):
                    return dict(ok=True, status='already_open', steps_used=0, stopped=None,
                                grip=self.feedback.signals(before), gap_m=self.current.gripper_opening,
                                gap_delta_m=0., holding=False, settled=True, error_m=None,
                                control_steps_left=self.limit-start, diagnostic=None,
                                actual_delta=None, tolerance_m=None)
                self.open_confirmed_at = None
                receipt = self.aperture(goal)
                if self.step > start:
                    self.goal = round(goal*10)/10 if receipt.ok else None
                    self.empty_close = (receipt.status == 'commanded' and round(goal*10) == 0
                                        and receipt.opening_m is not None
                                        and receipt.opening_m <= self.feedback.empty_m)
                    if self.empty_close:
                        self.goal = 0
            else:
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
        extra = {}
        if self.review:
            gap = self.current.gripper_opening
            extra = dict(gap_m=gap, gap_delta_m=gap-before['arm'].gap_m)
            if self.preview and op == 'move':
                measured = contact.progress(before['arm'].position, self.current.eef_pos, pose[:3])
                extra.update(kind=kind, target_xyz=pose[:3], actual_xyz=self.current.eef_pos,
                             advance_m=measured['advance_m'], lateral_m=measured['lateral_m'])
            if op == 'gripper' and not receipt.ok and receipt.status == 'commanded':
                stop = 'empty_or_lost' if self.goal == 0 else 'grip_unconfirmed'
            if receipt.status == 'stalled' and op == 'move':
                old = self.recovery
                repeated = bool(old and np.linalg.norm(np.subtract(pose[:3],old['target'])) < .005)
                self.recovery = dict(target=pose[:3], residual_m=receipt.error_m,
                    repeat_blocked=repeated, hint='Check support and clearance. Try a different contact or retreat.')
                if self.preview:
                    diag = getattr(receipt,'diagnostic',None)
                    if (kind not in ('move','slide','xyz','pose','delta') or len(path)>1
                            or len(pose)!=3 or stop!='stalled'
                            or abs(extra['gap_delta_m']) >= .004 or getattr(diag,'possible_slip',False)):
                        measured['retreat_xyz'] = None
                    self.recovery.update(measured, step=self.step, slow=getattr(diag,'slow_channels',()),
                                         joint_margin_rad=getattr(diag,'margin_rad',None))
                    if measured['advance_m'] >= .015:
                        self.recovery['hint'] = 'Hand advanced. Measure the object before another push.'
                    elif repeated:
                        self.recovery['hint'] = 'Little progress. Change contact or posture. Do not push harder.'
            elif receipt.ok:
                self.recovery = None
            elif self.preview and self.step > start:
                self.recovery = None
            self.paused = bool(stop)
            if self.carry_preview is not None:
                self.carry_preview.after_action(receipt, self.current, stop, self.goal == 0)
            if self.paired:
                self.paired.after_action(receipt, start, before['arm'], after['arm'], path)
                if receipt.status == 'stalled' and op == 'move':
                    diag = getattr(receipt, 'diagnostic', None)
                    blocked = self.retry_blocked(path)
                    self.recovery.update(repeat_blocked=blocked, tail_gain_m=precision.tail_gain(diag),
                                         hint=precision.stall_advice(diag, blocked))
                    stall = self.paired.stall
                    if stall:
                        self.recovery.update(attempts=stall.repeats, hand_gain_m=round(stall.gain_m,5))
                if op == 'gripper':
                    extra['settled'] = getattr(receipt, 'settled', None)
                    if (self.step > start and self.goal == 1 and not stop
                            and extra['settled'] is True and gap >= PANDA_OPEN_GAP):
                        self.open_confirmed_at = self.step
                extra.update(self.paired.record(receipt, start, stop))
        return dict(ok=bool(receipt.ok and not stop),status=receipt.status,steps_used=self.step-start,
                    stopped=stop,error_m=receipt.error_m,
                    grip=self.feedback.update(self.step,after,before,stop),**extra)


def run(toolkit,instruction,reply,record,*,control_budget,turns,seconds,camera_source,spawn=worker,
        review_actions=False,contact_motion=False,precision_motion=False,protect_placements=False):
    ctrl = Panda(toolkit,control_budget,review_actions=review_actions,contact_motion=contact_motion,
                 precision_motion=precision_motion,protect_placements=protect_placements)
    caps = dict(arms=['arm'],depth=ctrl.depth,sync=False,grip_measured=True,
                feedback_resolution='native_command')
    def reviewed_reply(packet, images, deadline):
        code = reply(packet,images,deadline)
        if code.strip() != 'FINISH':
            return code
        if ctrl.paired:
            review = ctrl.paired.finish.request(ctrl.step, packet['turns_left'], ctrl.limit-ctrl.step)
            ctrl.paired.review_request = review
        else:
            review = 'compare' if packet['turns_left'] > 1 and ctrl.review_step != ctrl.step else None
        if review:
            # Spend one of the original turns, never a simulator step, on visual review.
            ctrl.review_step = ctrl.step
            record(dict(visual_review_requested=ctrl.step, review=review))
            if review == 'inspect':
                return "print('Use historical wrist views only for identity. Measure current source and destination, then correct a mismatch if safe.')"
            return "print('The environment has not reported success. Inspect the unmet conditions and plan a safe correction.')"
        return code

    guide = GUIDE
    if review_actions:
        caps.update(continuous_opening=True,review_actions=True)
        guide += REVIEW
    if ctrl.layout:
        caps.update(compartments=True)
        guide += LAYOUT_GUIDE
        perception = Path(__file__).resolve().parents[2] / 'perception'
        layout_digest = hashlib.sha256(b'\0'.join((perception / file).read_bytes() for file in
                                                 ('compartments.py','measure.py','geometry.py'))).hexdigest()
    if contact_motion:
        caps.update(contact_motion=True)
        guide += CONTACT_GUIDE
        files = (perception/'panel.py', perception.parent/'manipulation/contact.py',
                 perception.parent/'manipulation/trajectory.py')
        layout_digest = hashlib.sha256(b'\0'.join([layout_digest.encode(), *(p.read_bytes() for p in files)])).hexdigest()
    if precision_motion:
        caps.update(precision_motion=True, region_measure=True, finish_comparison=True, look=True,
                    step_estimate=True)
        guide += precision.GUIDE + motion_budget_hint()
    if protect_placements:
        caps['protected_placements'] = True
        guide += placement_guard.GUIDE
    if ctrl.carry_preview is not None:
        caps['carry_preview'] = True
        guide += precision.CARRY_GUIDE
    result = loop(ctrl,'libero-pro',instruction,reviewed_reply if review_actions else reply,
                  record,program(bool(ctrl.layout),contact_motion,precision_motion,protect_placements),
                  guide,turns,seconds,
                  caps,'panda-native',spawn=spawn)
    if ctrl.layout:
        result['layout_sha256'] = layout_digest
    if precision_motion:
        modules = (precision, precision.execution_review)
        if protect_placements:
            modules += (placement_guard,)
        if ctrl.carry_preview is not None:
            from simpleharness.manipulation import carry_review, payload
            modules += carry_review, payload
        result['precision_sha256'] = hashlib.sha256(
            b'\0'.join(Path(m.__file__).read_bytes() for m in modules)).hexdigest()
    return dict(result,camera_source=camera_source,step_limit=control_budget)


def initial_detail(packet, images, robot):
    """Include the reset RGB for identification only. All geometry uses the original grid."""
    if packet['turn'] != 1:
        return packet, images
    if packet['state']['step'] != 0:
        raise ValueError('Initial detail requires the reset observation')
    rgb = np.asarray(robot.image('agentview', resolution='high', step=0))
    h, w = images['agentview'].shape[:2]
    if rgb.dtype != np.uint8 or rgb.shape != (4*h, 4*w, 3):
        raise ValueError('Unexpected reset RGB dimensions')
    frames = dict(images, initial_detail=rgb)
    info = dict(packet, image_order=list(frames), initial_detail=(
        'The final image is a 4x detailed view of the initial agentview for reading labels. '
        'Use the first image for all pixel queries. Divide detail row and column by 4 '
        'and round down to get the corresponding initial camera pixel.'))
    return info, frames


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
                               binary=binary, fast=getattr(args,'fast',False))
        try:
            with (args.output/'cells.jsonl').open('x') as log:
                def record(row):
                    print(json.dumps(row,allow_nan=False),file=log,flush=True)

                def reply(packet,images,deadline):
                    toolkit._cell_index = packet['turn']
                    if getattr(args,'initial_detail',False):
                        packet, images = initial_detail(packet,images,robot)
                    packet = plain(packet)
                    record(dict(observation=packet))
                    snapshot = json.dumps(packet),tuple(_to_png(im) for im in images.values())
                    code = ''.join(planner(snapshot,Event(),monotonic()+deadline-perf_counter()))
                    record(dict(code=code))
                    return code

                result = run(toolkit,card.task_language,reply,record,control_budget=budget,
                             turns=args.turns,seconds=args.seconds,camera_source=camera_source,
                             review_actions=args.review_actions,contact_motion=args.contact_motion,
                             precision_motion=args.precision_motion,
                             protect_placements=getattr(args,'protect_placements',False))
        finally:
            planner.close()
        result.update(model=args.model,seed=cell.seed,task=cell.task,suite=cell.suite,
                      service_tier=planner.service_tier, initial_detail=getattr(args,'initial_detail',False),
                      success=bool(robot._backend.solved()),status='completed')
        (args.output/'result.json').write_text(json.dumps(result,indent=2))
        return result
    finally:
        stop_all(kit,daemons)
