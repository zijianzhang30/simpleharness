"""Optional LIBERO-only fine motion and paired feedback for the shared loop."""
from collections import deque
from dataclasses import asdict

import numpy as np

from simpleharness.feedback.motion_review import MotionReview
from simpleharness.manipulation import so3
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
Translation tolerance for delta is 20% of distance, clipped to 2-12 mm.
Use speed 0.1 to 1. For clear travel, via=[p1,p2] blends absolute waypoints
of the same length as the goal. Keep each planar leg within 0.30 m.
Use move(...,preview=True) for reach and nominal steps. It cannot see collisions.
Inspect actual_delta, diagnostic, gap and both views. If review adds images,
they show the pre-stall agentview and wrist after the two current views.
Before grasping, check the object's full extent and whether its final orientation
allows the next action. Choose an interior landing point with clearance.
After release measure placement again relative to the support. Check every
object and relation. Correct visible errors when practical within budget.
"""


# The worker only sends values. All validation and actuation stay on the host.
API = """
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


class PairedFeedback:
    """Expose executed actions, pairing current and prior frames by transition ID."""
    def __init__(self, memory):
        self.read = memory.read
        self.review = MotionReview()
        self.pending = self.packet = None
        self.history = deque(maxlen=5)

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
        if self.packet:
            packet['review'] = self.packet
