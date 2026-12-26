"""Optional LIBERO-only fine motion and paired feedback for the shared loop."""
from collections import deque
from dataclasses import asdict
from importlib.util import find_spec
from math import ceil, dist, isfinite

import numpy as np

from simpleharness.feedback.motion_review import MotionReview
from simpleharness.feedback.progress import GRIP_LIMIT
from simpleharness.manipulation.trajectory import Profile
from simpleharness.feedback import execution_review
from simpleharness.manipulation import so3
from simpleharness.manipulation.carry_review import review_transfer
from simpleharness.manipulation.payload import estimate_payload, recheck_raised_payload
from simpleharness.manipulation.planning import PlanRejected
from simpleharness.adapters.llm4robot.r5_kinematics import matrix


GUIDE = """Use persistent Python cells. Combine compatible actions only while each
receipt.ok holds and the next motion is clear. Stop for new images at contact.
Panda geometry: xyz is the grip site between fingers, about 9 mm behind the tips.
arm.approach_axis and arm.jaw_axis (keys in the arm dict) are measured world
directions toward the tips and across the fingers. Max opening 0.08 m.
robo.move('arm',xyz,rot=None,speed=1.) also accepts these alternatives:
robo.move(pose=[x,y,z,pitch,yaw,roll],speed=.6) or omit roll or all angles.
Angles are radians. Start facing down. Tilt toward +Y, turn about world Z,
then twist about hand Z. arm['pose6'] gives the measured six-value convention.
robo.move(delta=[dx,dy,dz],speed=.5) gives precise world offsets. You can
append a local hand rotation VECTOR [rx,ry,rz] in radians (norm at most pi).
Translation tolerance for delta and short straight XYZ corrections without
rotation or waypoints is 20% of distance, clipped to 2-12 mm.
Use speed 0.1 to 1. For clear travel, via=[p1,p2] blends absolute waypoints
of the same length as the goal. Limit each leg and the overall start-to-goal
XY displacement to 0.30 m per call. A via point cannot extend this limit.
For multi-stage tasks compare routes before picking or retrying. Print
robo.estimate_steps([p1,p2],speed=[1.,.5],gripper_calls=2) for separate
absolute XYZ or six-value stops from here. Speed may also be a single ratio.
Each stationary gripper call reserves up to 20 ticks for measured settling.
Use one direct command when clear. Stage the opening only for clearance or support.
remaining_after_reserve includes the full allowance per gripper call. Leave
extra steps for settling, corrections and closure. Skip redundant stops only
in clear space. Cost alone cannot verify reach, clearance or a successful grasp.
Use robo.move(...,preview=True) for reach and nominal steps. It cannot see collisions.
On split_planar_move, preview separate calls. Check clearance and the measured
endpoint after each move. Reposition first if the direct line is obstructed.
Inspect actual_delta, diagnostic, gap and both views. Stall reviews can append
the previous camera pair. For finish comparisons follow image_order.
Use frame_ids or f=robo.observe(camera) and f.id for saved views in this episode.
look(id, crop=(top,left,bottom,right), zoom=4, marks=[(row,col)]) displays RGB
in the next observation after the camera views. All keywords are optional.
robo.look is identical to look. Use a camera name, saved ID or list of IDs,
integer zoom 1..8, original pixel coordinates and exclusive bottom/right. See image_order and look_views. Depth queries still
use the current full frame. Crops cannot confirm current positions after motion.
Before grasping, zoom in on similar items and compare markings and shape.
After a short lift, verify identity against remaining items before carrying.
Check the full extent in its intended orientation against the opening and sweep.
For check_region, above_walls_m is sample Z minus each visible wall height
(-u,+u,-v,+v). Check high points and both ends before closing. Positive values
flag protrusion above that wall. XY alone cannot verify clearance or identity.
After release measure placement again relative to the support. Check every
object and relation. Correct visible errors when practical within budget.
robo.measure(camera,(top,left,bottom,right),z_band=None) summarizes the
visible surface in a tight crop in world metres (bottom/right exclusive).
Use an optional (low,high) world Z band to exclude supporting surfaces.
Check count, center_xyz, size_xyz and yaw_rad. Background can bias a crop.
During final review, use fresh depth samples on the object and support or
robo.check_region. Compare labeled reference images only with the fixed view.
An open gripper, a moved hand or a single inside pixel cannot prove completion.
"""

CARRY_GUIDE = """
After a full close with possible contact, lift at least 4 cm when safe and
confirm the object moved with the hand. Preview the next straight transfer
with robo.move('arm',xyz,preview=True). If present, inspect p.carry['status']
before moving. A visible_conflict flags an observed surface near the payload.
If lift_xyz is present, preview and execute the lift first, then recheck
the scene and preview the raised transfer. Use raised_target_xyz for a
translation or raised_pose with robo.move(pose=...,preview=True) for a
six-value pose. The latter checks the shortest rotation.
Those points only stage the transfer. Recheck placement before descending.
near_at_start calls for inspecting the current grasp and nearby surfaces.
No result, insufficient_evidence or no_visible_conflict leaves clearance
unconfirmed. Check the whole gripper, payload and intended contact visually.
p.ok still reports kinematic feasibility and available steps.
"""


class CarryPreview:
    """Keep the most recent measured close and review the current RGB-D scene."""

    def __init__(self, views):
        self.views = views
        self.grasp = None
        self.verified_lift = None
        self.cache = None

    @classmethod
    def from_toolkit(cls, toolkit):
        views = getattr(toolkit, '_carry_views', None)
        return cls(views) if callable(views) and find_spec('scipy') is not None else None

    def after_action(self, receipt, state, stop, closed):
        if not receipt.steps:
            return
        self.cache = None
        if receipt.action == 'gripper':
            self.grasp = state if closed and not stop and receipt.holding is True else None
            self.verified_lift = None
        elif (receipt.holding is not True or (stop and stop.startswith('arm_'))
              or getattr(getattr(receipt, 'diagnostic', None), 'possible_slip', False)):
            self.grasp = None
            self.verified_lift = None

    def _estimate(self, state):
        anchors, current = self.views(self.grasp, state)
        try:
            return estimate_payload((self.grasp, anchors), state, current)
        except PlanRejected:
            if self.verified_lift is None:
                raise
            # Finger seating can change slightly after closing. The fallback
            # still needs strong evidence from the new depth observation.
            previous, payload = self.verified_lift
            return recheck_raised_payload(previous, payload, state, current[0])

    def inspect(self, state, path, kind):
        grasp = self.grasp
        if (grasp is None or kind not in ('move', 'xyz', 'pose', 'delta')
                or len(path) != 1 or len(path[0]) not in (3, 6)
                or state.eef_pos[2] - grasp.eef_pos[2] < .04):
            return None
        target = path[0]
        dx, dy, dz = np.subtract(target[:3], state.eef_pos)
        if np.hypot(dx, dy) < max(.04, 2*abs(dz)):
            return None
        if self.cache is None or self.cache[0] != state.step:
            try:
                payload = self._estimate(state)
            except PlanRejected:
                payload = None
            if payload is not None:
                self.verified_lift = state, payload
            self.cache = state.step, payload
        payload = self.cache[1]
        if payload is None:
            return dict(status='insufficient_evidence')
        rotation = so3.hand(target[3:]) if len(target) == 6 else None
        result = asdict(review_transfer(payload.samples, payload.obstacles, state.eef_pos,
                                       so3.measured(state.eef_quat), target[:3],
                                       target_rotation=rotation))
        if result['lift_m'] is not None:
            lift = np.array([0., 0., result['lift_m']])
            result['lift_xyz'] = np.add(state.eef_pos, lift).tolist()
            raised = np.add(target[:3], lift).tolist()
            if rotation is None:
                result['raised_target_xyz'] = raised
            else:
                result['raised_pose'] = [*raised, *target[3:]]
        return result


# The worker only sends values. All validation and actuation stay on the host.
API = """
def look(ids, *, crop=None, zoom=1, marks=()):
    request('look',ids,crop,zoom,marks)
robo.look=look
robo.observe=lambda camera='agentview':SimpleNamespace(
    id=request('frame_id',camera),camera=camera,rgb=request('image',camera))
def precise_move(arm='arm',xyz=None,rot=None,*,pose=None,delta=None,speed=1.,via=(),preview=False):
    if type(preview) is not bool or sum(v is not None for v in (xyz,pose,delta))!=1:
        raise ValueError('Use exactly one of xyz, pose or delta and a boolean preview')
    if rot is not None and xyz is None:
        raise ValueError('rot is only used with xyz')
    kind,point = ('xyz',xyz) if xyz is not None else (('pose',pose) if pose is not None else ('delta',delta))
    args = (arm,point,rot,kind,speed,via)
    if preview:
        return SimpleNamespace(**request('preview',*args))
    return action('move',*args)
robo.move=precise_move
robo.estimate_steps=lambda stops,*,speed=1.,gripper_calls=0:request(
    'estimate_steps',stops,speed,gripper_calls)
robo.measure=lambda camera,box,z_band=None:request('measure',camera,box,z_band)
"""


def vector(values, sizes):
    if (not isinstance(values,(tuple,list)) or len(values) not in sizes or
            any(type(x) not in (int,float) or not np.isfinite(x) for x in values)):
        raise ValueError('Expected finite numeric coordinates with matching dimensions')
    return list(values)


def path(state, args):
    _, point, rotation, mode, speed, via = args
    if type(speed) not in (int,float) or not .1 <= speed <= 1:
        raise ValueError('Speed must be a ratio in [0.1, 1]')
    if not isinstance(via,(list,tuple)) or len(via)>7:
        raise ValueError('Use at most seven waypoints')
    if mode != 'xyz' and rotation is not None:
        raise ValueError('Use rot only with xyz')
    if mode == 'delta':
        if via:
            raise ValueError('Waypoints require an absolute target')
        delta = vector(point,(3,6))
        goal = (list(so3.relative(state,delta)) if len(delta)==6 else
                np.add(state.eef_pos,delta).tolist())
    elif mode == 'pose':
        goal = vector(point,(3,5,6))
    elif mode == 'xyz':
        goal = vector(point,(3,))
        if rotation is not None:
            goal.extend(so3.angles(matrix(rotation)))
    else:
        raise ValueError('Unknown motion mode')
    points = [vector(p,(len(goal),)) for p in via] + [goal]
    return points, mode, speed


def tail_gain(diag):
    if diag and diag.recent_ticks >= 5 and 'translation' in diag.slow_channels:
        return diag.xyz_gain_m
    return None


def stall_advice(diag, blocked):
    if diag and diag.possible_slip:
        return 'Gap narrowed. Inspect the payload and support before moving or opening.'
    if blocked:
        return 'Little progress or moving away. Check clearance and change approach before pushing again.'
    if diag and 'rotation' in diag.slow_channels:
        return 'Rotation lagged. Check the wrist sweep and joint limits. Separate translation and turn in clear space.'
    gain = tail_gain(diag)
    if gain is not None and gain < .002:
        return 'Translation slowed near the end. Check for rim or finger interference. Re-measure before repositioning.'
    return 'Check object motion and gripper clearance before continuing. Hand travel alone is inconclusive.'


def planar_limit(start, path):
    """Check flight legs and the independent move_pose start-to-goal guard."""
    limit = .30
    previous = start
    for index, end in enumerate(path):
        distance = dist(previous[:2], end[:2])
        if not isfinite(distance):
            raise ValueError('Invalid planar distance')
        if distance > limit:
            result = dict(ok=False, status='split_planar_move', scope='leg',
                          waypoint=index, min_legs=ceil(distance/limit))
            if len(path) == 1 and len(end) == 3 and distance <= 2*limit:
                result['midpoint_xyz'] = ((np.asarray(start[:3]) + end) / 2).tolist()
            return result
        previous = end
    distance = dist(start[:2], previous[:2])
    if distance > limit:
        return dict(ok=False, status='split_planar_move', scope='command',
                    min_legs=ceil(distance/limit), detail='Split into separate move calls. Recheck after each move.')
    return None


def estimate_steps(state, remaining, stops, speed, gripper_calls):
    """Budget separate, rest-to-rest moves from measured pose without actuating."""
    if not isinstance(stops,(tuple,list)) or not 1 <= len(stops) <= 32:
        raise ValueError('Use 1..32 absolute stops')
    if type(gripper_calls) is not int or not 0 <= gripper_calls <= 32:
        raise ValueError('Expected 0..32 gripper calls')
    speeds = speed if isinstance(speed,(tuple,list)) else [speed]*len(stops)
    if len(speeds)!=len(stops) or any(type(s) not in (int,float) or not .1<=s<=1 for s in speeds):
        raise ValueError('Use one speed or a speed per stop in [0.1, 1]')
    current = np.r_[state.eef_pos, so3.log(so3.measured(state.eef_quat))]
    costs = []
    for i,(stop,ratio) in enumerate(zip(stops,speeds)):
        stop = vector(stop,(3,6))
        limit = planar_limit(current, [stop])
        if limit:
            return dict(limit, waypoint=i)
        goal = current.copy()
        goal[:3] = stop[:3]
        if len(stop)==6:
            goal[3:] = so3.log(so3.hand(stop[3:]))
        ticks = Profile(current,goal,ratio).steps
        if ticks > 150:
            return dict(status='over_command_budget',waypoint=i,planned_steps=ticks)
        costs.append(ticks)
        current = goal
    reserve = gripper_calls*GRIP_LIMIT
    left = remaining - sum(costs) - reserve
    return dict(status='estimate' if left>=0 else 'over_budget',move_steps=costs,
                planned_steps=sum(costs),gripper_reserve=reserve,remaining_after_reserve=left)


def fine_delta(state, path, kind):
    """Match small absolute corrections to the native delta servo, never rotate or blend."""
    if kind not in ('move', 'xyz', 'pose', 'retreat', 'slide') or len(path) != 1 or len(path[0]) != 3:
        return None
    delta = np.subtract(path[0], state.eef_pos)
    if 0 < np.linalg.norm(delta) < .060:
        return delta.tolist()
    return None


class PairedFeedback:
    """Expose executed actions, pairing current and prior frames by transition ID."""
    def __init__(self, memory):
        self.read = memory.read
        self.review = MotionReview()
        self.pending = self.packet = None
        self.history = deque(maxlen=5)
        self.finish = execution_review.FinishReview()
        self.stall = None
        self.review_request = None
        self.grasp_z = None
        self.check_lift = False
        self.lift_frames = deque(maxlen=2)

    def wrist_references(self, step):
        return {f'lift_wrist_{t}': self.read(frame=frame, camera='wrist').rgb
                for t, frame in self.lift_frames if t < step}

    def blocked(self, state, path):
        if self.stall is None:
            return False
        # Changing the spelling to a pose with unchanged attitude must not
        # bypass a blocked translation. A separate turn in place stays possible.
        first = path[0]
        if len(first) == 6 and so3.distance(first, state) > .05:
            return False
        if len(first) == 5 and any(abs(np.arctan2(np.sin(a-b), np.cos(a-b))) > .05
                                   for a,b in zip(first[3:], (state.eef_pitch,state.eef_yaw))):
            return False
        return self.stall.blocks(state.eef_pos, first[:3])

    def after_action(self, receipt, start, before, after, path):
        if not receipt.steps:
            return
        if receipt.action == 'gripper' or receipt.holding is False:
            self.check_lift = False
            self.grasp_z = None
        if receipt.action == 'gripper':
            if after.gap_m - before.gap_m > .004:
                self.finish.opening(start, self.read(frame=receipt.before, camera='agentview').rgb)
            elif before.gap_m - after.gap_m > .004 or after.squeezing:
                self.finish.closing()
                if after.squeezing and receipt.holding is True:
                    self.grasp_z = after.position[2]
        elif (self.grasp_z is not None and receipt.holding is True
              and receipt.after is not None and after.position[2] - self.grasp_z >= .03):
            self.finish.lifted(start + receipt.steps,
                               self.read(frame=receipt.after, camera='agentview').rgb)
            self.lift_frames.append((start + receipt.steps, receipt.after))
            self.check_lift = True
            self.grasp_z = None
        diag = getattr(receipt, 'diagnostic', None)
        if (receipt.status == 'stalled' and receipt.action == 'move' and len(path) == 1
                and (len(path[0]) == 3 or (diag and 'translation' in diag.slow_channels))):
            self.stall = execution_review.StalledApproach.measure(
                before.position, after.position, path[0][:3], self.stall,
                tail_gain_m=tail_gain(diag))
        else:
            self.stall = None

    def record(self, receipt, step, stop):
        diagnostic = getattr(receipt,'diagnostic',None)
        details = dict(actual_delta=receipt.actual_delta,
                       diagnostic=asdict(diagnostic) if diagnostic is not None else None,
                       tolerance_m=receipt.tolerance_m, holding=receipt.holding,
                       control_steps_left=receipt.control_steps_left)
        if receipt.steps:
            self.pending = receipt
            self.history.append(dict(step=step,action=receipt.action,status=receipt.status,
                target=receipt.target,relative=receipt.relative,steps=receipt.steps,
                stopped=stop,opening_m=receipt.opening_m,**details))
        return details

    def capture(self, fixed, wrist, images):
        self.packet = None
        if self.pending is None:
            return
        before = []
        self.packet = self.review.packet(self.pending,fixed,wrist,self.read,before,True)
        self.pending = None
        if before:
            images['before_agentview'],images['before_wrist'] = before

    def enrich(self, packet):
        packet['measured_actions'] = list(self.history)
        if self.check_lift:
            packet['lift_check'] = (
                'Check the lifted item against the requested identity and similar items left '
                'behind. Verify clearance and estimate_steps through release and any later closure.')
            self.check_lift = False
        if self.review_request:
            packet['finish_review'] = self.review_request
            self.review_request = None
        if self.packet:
            packet['review'] = self.packet
