"""One episode of public, RGB-only dual-arm control. The native client owns scoring."""
from dataclasses import dataclass

import numpy as np

from .aligned_motion import HexaMotion, joint_observation
from simpleharness.perception.aligned_vision import Vision
from simpleharness.perception.inspection import CropQueue
from simpleharness.manipulation import Hand, RouteError
from simpleharness.feedback import Feedback
from simpleharness.feedback.grip import STABLE_GAP_M, check_opening, check_preview
from simpleharness.adapters.llm4robot.r5_kinematics import quaternion, unit
from simpleharness.adapters.llm4robot.r5_regrasp import refine_axis
from simpleharness.perception.stereo import table_height
from .x5 import ARMS


def angle(a, b):
    return float(np.degrees(np.arccos(np.clip((np.trace(a.T @ b)-1)/2,-1,1))))


def relative(arms):
    l, r = arms['left'], arms['right']
    return r['R'].T @ (l['xyz']-r['xyz']), r['R'].T @ l['R']


def deviation(before, after):
    p,r = before
    x,y = after
    return float(np.linalg.norm(p-x)), angle(r,y)


@dataclass
class _Squeeze:
    """One measured closure, including any waits after a short settling budget."""
    origin: Hand
    previous_gap: float | None = None
    still: int = 0

    def settled(self, gap):
        stable = gap is not None and self.previous_gap is not None and abs(gap-self.previous_gap) <= STABLE_GAP_M
        self.previous_gap = gap
        self.still = self.still+1 if stable else 0
        return self.still >= 2


class _Settle:
    """Repeat the final action while joints or newly closing fingers are moving."""
    max_steps = 8
    tolerance_rad = .01
    still_rad = .001

    def __init__(self, targets):
        self.targets = targets
        self.still = dict.fromkeys(targets, 0)
        self.previous = {}

    def check(self, arms, errors):
        pending = False
        reason = 'converged'
        for arm,(p,r) in self.targets.items():
            state = arms[arm]
            q = state['q']
            previous = self.previous.get(arm)
            self.previous[arm] = q.copy()
            if errors[arm] <= self.tolerance_rad:
                self.still[arm] = 0
                continue
            # Small joint deviations can cancel at the tool. Avoid spending
            # native steps on an already precise pose, even on a loaded arm.
            if (errors[arm] < .05 and np.linalg.norm(p-state['xyz']) < .005
                    and angle(r,state['R']) < 1.):
                self.still[arm] = 0
                reason = 'pose_close'
                continue
            pending = True
            stationary = previous is not None and np.max(abs(q-previous)) < self.still_rad
            self.still[arm] = self.still[arm]+1 if stationary else 0
            if self.still[arm] >= 2:
                return 'stalled'
        return None if pending else reason


class Controller:
    def __init__(self, source, benchmark, backend=None):
        if benchmark not in ('robotwin','robodojo','robosuite'):
            raise ValueError('Unknown platform')
        if benchmark == 'robosuite' and backend is None:
            raise ValueError('robosuite requires the Panda motion backend')
        self.source, self.benchmark = source, benchmark
        self.crops = CropQueue() if benchmark in ('robotwin', 'robosuite') else None
        self.vision = Vision(getattr(source,'camera_source',
                             'benchmark_config_and_urdf' if benchmark=='robodojo' else 'simulator'))
        self.feedback = Feedback(track_closure=benchmark in ('robotwin', 'robosuite'))
        self.unsettled = {}
        self.suggestion = None
        self.load_motion = {}
        self.frame = None
        self.motion = backend
        self.refresh()

    @property
    def remaining(self):
        return int(self.source.env.step_lim)-self.source.step

    def refresh(self):
        if self.source.over or self.remaining <= 0:
            raise RuntimeError('Episode ended')
        if self.frame == self.source.step:
            return
        self.suggestion = None
        self.load_motion = {}
        if self.frame is not None and hasattr(self.source,'proprio'):
            joints, commands, gaps = self.source.proprio()
        else:
            joints, commands, gaps, images, cameras = self.source._read()
            self.vision.update(self.source.step,images,cameras)
        if self.frame is None:
            self.table = dict(z=.765,method='benchmark_config')
            if self.benchmark == 'robosuite':
                self.table = dict(z=self.motion.chains['left'].rig.table_z,method='public_arena_spec')
            elif self.benchmark == 'robotwin':
                self.table = (table_height(images,cameras,far_y=.35) if 'head' in cameras
                              else dict(method='unknown',z=None))
                if self.table['z'] is not None and not .70 <= self.table['z'] <= .745:
                    self.table = dict(method='unknown',z=None,reason='outside_workspace_range')
            if self.motion is None:
                self.motion = HexaMotion(self.benchmark,self.table['z'])
        self.arms, self.hands = {}, {}
        for a in ARMS:
            chain = self.motion.chains[a]
            q = joint_observation(joints[a], count=len(chain.low) if hasattr(chain,'low') else 6)
            pose = chain.grasp_pose(q)
            p,r = pose[:3,3], pose[:3,:3]
            g = float(commands[a])
            if not 0 <= g <= 1:
                raise ValueError('Invalid gripper command')
            gap = gaps[a]
            self.hands[a] = Hand(p,gap,g<=.05,measured=gap is not None)
            self.arms[a] = dict(q=q,xyz=p,R=r,quat_wxyz=quaternion(r),command=g,gap=gap)
            if hasattr(self.source,'opening'):
                self.arms[a]['opening'] = self.source.opening[a]
        self.frame = self.source.step

    def append_crops(self, packet, frames):
        if self.crops is None or not self.crops.pending:
            return frames
        order = list(frames)
        if self.benchmark == 'robotwin':
            # The RoboTwin host transmits the three named cameras in CAMS order.
            from simpleharness.adapters.robotwin.observations import CAMS
            order = [c for c in CAMS if c in frames]
        return {**frames, **self.crops.take(packet, order)}

    def capture(self):
        self.refresh()
        if self.vision.step != self.frame:
            self.vision.update(self.frame,*self.source.capture())
        return self.vision.images

    def state(self):
        self.refresh()
        state = dict(self.arms,step=self.frame,remaining=self.remaining,table=self.table,
                     head_source=self.vision.source,**self.feedback.state(self.hands))
        for arm in self.unsettled:
            state['grip'][arm] = 'grip_unsettled'
        if self.suggestion:
            state['suggestion'] = self.suggestion
        if self.load_motion:
            state['load_motion'] = self.load_motion.copy()
        return state

    def _plan(self, poses, grips, linear, preview, exchange=False):
        if not preview:
            self.suggestion = None
        try:
            return self.motion.plan(self.arms,poses,grips,self.remaining,
                                    linear=linear,exchange=exchange)
        except RouteError as exc:
            if preview or grips or exchange:
                raise
            alt = self.motion.suggest(self.arms,poses,self.remaining,exc,linear=linear)
            if not alt:
                raise
            self.suggestion = dict(alt,step=self.frame)
            raise ValueError(f"{exc}. Inspect {alt['kind']} preview in robo.state()['suggestion']") from exc

    def _check_spacing(self, plan):
        start = relative(self.arms)
        for i in range(plan.actions.steps):
            poses = {}
            for a in ARMS:
                tcp = self.motion.chains[a].grasp_pose(plan.actions.joints[a][i])
                poses[a] = dict(xyz=tcp[:3,3], R=tcp[:3,:3])
            err,rot = deviation(start,relative(poses))
            if err > .012 or rot > 5:
                raise ValueError('Independent paths would disturb the shared load')

    def execute(self, plan, preview, *, required=(), verified=False, rigid=False, wait=0,
                axis_guard=None):
        start = self.frame
        count = wait or plan.actions.steps
        if count > self.remaining:
            raise ValueError('Insufficient steps')
        if rigid:
            self._check_spacing(plan)
        # Only a new measured squeeze gets a settling window. An already loaded
        # hand must retain its original loss threshold on every native step.
        closing = {a for a,h in self.hands.items() if h.measured and not h.squeezing
                   and plan.actions.commands[a][-1] <= .05}
        limit = (getattr(self.source, 'squeeze_settle_steps', _Settle.max_steps)
                 if closing else _Settle.max_steps)
        allowance = min(limit, self.remaining-count) if not wait and (plan.targets or closing) else 0
        # Dojo's estimated-grip backend mutates its load tracker in support().
        # The measured adapters use the same read-only checks for both calls.
        if not preview or self.feedback.track_closure:
            if self.unsettled and (plan.targets or not self.unsettled.keys().isdisjoint(required)):
                raise ValueError('Gripper still closing. Wait at least 3 steps and check the grasp')
            self.feedback.guard_opening({a:float(max(plan.actions.commands[a])) for a in ARMS},
                                        {a:self.arms[a]['command'] for a in ARMS},
                                        self.hands if self.feedback.track_closure else None,
                                        self.unsettled)
            self.feedback.support(self.hands,required,verified if self.benchmark == 'robodojo' else False)
        if preview:
            return dict(plan.summary(),ok=True,steps=count,steps_used=0,
                        settle_limit=allowance,requires_support=list(required))

        before, ref = self.hands.copy(), relative(self.arms)
        self.unsettled.update({a:_Squeeze(before[a]) for a in closing})
        for a, squeeze in list(self.unsettled.items()):
            if plan.actions.commands[a][-1] > .05:
                del self.unsettled[a]
            else:
                # A mid-closure gap is never a load reference, even across Cells.
                before[a] = squeeze.origin
        stopped = None
        settle = _Settle(plan.targets)
        settle_reason = None
        pre_settle_errors = None
        lag_steps, peak_lag, peak_radial = 0, 0., 0.
        if axis_guard is not None:
            active,pivot,axis,tolerance = axis_guard
            direction = unit(axis)
            initial = self.arms[active]
            offset = initial['R'].T @ (np.asarray(pivot)-initial['xyz'])
        # Holds use exactly the same native step, terminal checks and feedback
        # guards as the trajectory, including the idle arm and both grippers.
        for i in range(count+allowance):
            if self.source.over:
                raise RuntimeError('Unexpected terminal state')
            index = 0 if wait else min(i,count-1)
            self.source._send(plan.actions,index)
            extra = max(0,i+1-count)
            if self.source.step != start+i+1:
                raise RuntimeError('Unexpected native action count')
            if self.source.over or self.remaining <= 0:
                return dict(ended=True,steps_used=i+1,settle_steps=extra,settle_reason='terminal')
            self.refresh()
            for a, squeeze in list(self.unsettled.items()):
                if a in closing and i+1 < count:
                    continue
                hand = self.hands[a]
                if squeeze.settled(hand.gap_m):
                    # Protect a settled grasp immediately while its partner finishes.
                    self.feedback.update(self.frame, {a:hand}, {a:squeeze.origin})
                    before[a] = hand
                    del self.unsettled[a]
            joint_errors = {a:float(np.max(abs(self.arms[a]['q']-plan.actions.joints[a][index])))
                            for a in ARMS}
            lag = max(joint_errors.values())
            peak_lag = max(peak_lag,lag)
            lag_steps = lag_steps+1 if lag > .35 else 0
            if lag_steps >= 2:
                stopped = 'joint_tracking_error'
            if axis_guard is not None:
                actual = self.arms[active]
                delta = actual['xyz'] + actual['R'] @ offset - pivot
                radius = np.linalg.norm(delta - direction*(direction @ delta))
                peak_radial = max(peak_radial,float(radius))
                if peak_radial > tolerance:
                    stopped = 'turn_axis_drift'
            stopped = self.feedback.loss(self.hands,before,required) or stopped
            if rigid:
                err,rot = deviation(ref,relative(self.arms))
                if err > .018 or rot > 8:
                    stopped = stopped or 'relative_pose_drift'
            if stopped:
                if extra:
                    settle_reason = 'interrupted'
                break
            if i+1 < count or not allowance:
                continue
            settle_reason = settle.check(self.arms,joint_errors)
            if settle_reason and not self.unsettled:
                break
            if extra == allowance:
                settle_reason = 'limit'
                if self.unsettled:
                    stopped = 'grip_unsettled'
                break
            if not extra:
                pre_settle_errors = self._position_errors(plan)
        errors = self._position_errors(plan)
        angles = {a:angle(r,self.arms[a]['R']) for a,(p,r) in plan.targets.items()}
        if any(e >= .012 for e in errors.values()) or any(d >= 6 for d in angles.values()):
            stopped = stopped or 'tcp_error'
        if self.vision.watches:
            self.capture()
            self.load_motion = self.vision.check_loads(self.arms)
            if any(v['status']=='inconsistent' for v in self.load_motion.values()):
                stopped = stopped or 'visual_motion_mismatch'
        self.unsettled = {a:s for a,s in self.unsettled.items() if self.hands[a].squeezing}
        observed = {a:h for a,h in self.hands.items() if a not in self.unsettled}
        self.feedback.update(self.frame,observed,before,stopped)
        state = self.state()
        return dict(ok=not stopped,error_m=errors,error_deg=angles,steps_used=self.frame-start,
                    settle_steps=extra,settle_reason=settle_reason,pre_settle_error_m=pre_settle_errors,
                    stopped=stopped,grip=state['grip'],state=state,assignment=plan.assignment,
                    peak_joint_error_rad=peak_lag,final_joint_error_rad=lag,
                    measured_radial_m=peak_radial if axis_guard is not None else None)

    def _position_errors(self, plan):
        return {a:float(np.linalg.norm(p-self.arms[a]['xyz'])) for a,(p,_) in plan.targets.items()}

    def dispatch(self, op, args):
        self.refresh()
        if op in ('act', 'route', 'turn', 'carry', 'release'):
            check_preview(args[3] if op == 'act' else args[-1])
        if op in ('locate','track','watch','region','image','camera','landmark','fit_head'):
            self.capture()
        vision = self.vision
        if op == 'state':
            return self.state()
        if op == 'look' and self.crops is not None:
            def resolve(name):
                if not isinstance(name, str) or name not in self.vision.images:
                    raise ValueError('Unknown camera')
                return self.capture()[name], dict(camera=name, step=self.frame)
            return self.crops.request(resolve, *args)
        if op == 'image':
            return vision.images[args[0]]
        if op == 'camera':
            cam = vision.cameras[args[0]]
            k = cam.intrinsics
            return dict(fx=k[0,0],fy=k[1,1],center=k[:2,2],
                        pose=cam.camera_to_world @ np.diag([1.,-1.,-1.,1.]))
        if op in ('locate','track','region'):
            return getattr(vision,op)(*args)
        if op == 'watch':
            arm,pixel,z,pair = args
            self.load_motion.pop(arm,None)
            return vision.watch(arm,self.arms[arm],pixel,z,pair)
        if op == 'landmark':
            arm,pixel,check = args
            return vision.landmark(self.arms[arm]['xyz'],pixel,check)
        if op == 'fit_head':
            result = vision.fit_head()
            self.load_motion.clear()
            return result
        if op == 'refine_axis':
            return refine_axis(*args)
        if op == 'tilts':
            poses,angles = args
            return self.motion.tilts(self.arms,poses,self.remaining,angles)
        if op == 'suggest':
            poses,linear = args
            try:
                plan = self.motion.plan(self.arms,poses,{},self.remaining,linear=linear)
            except RouteError as exc:
                alt = self.motion.suggest(self.arms,poses,self.remaining,exc,linear=linear)
                return dict(step=self.frame,reason=str(exc),candidate=alt)
            return dict(step=self.frame,reason=None,candidate=dict(kind='exact',linear=linear,**plan.summary()))
        if op == 'approaches':
            return self.motion.approaches(self.arms,*args,budget=self.remaining)
        if op == 'matches':
            left,right,limit,linear = args
            return self.motion.matches(self.arms,left,right,self.remaining,limit=limit,linear=linear)
        if op == 'turn':
            arm,pivot,axis,deg,rise,tolerance,verified,preview = args
            plan,peak = self.motion.turn(self.arms,arm,pivot,axis,deg,rise,self.remaining,tolerance)
            axis = unit(axis)
            center = pivot + axis*(axis @ (self.arms[arm]['xyz']-pivot))
            return dict(self.execute(plan,preview,required=[arm],verified=verified,
                                     axis_guard=(arm,center,axis,tolerance)),radial_m=peak)
        if op == 'carry':
            center,separation,verified,preview = args
            poses = self.feedback.carry(self.hands,center,separation)
            plan = self.motion.plan(self.arms,poses,{},self.remaining,linear=True)
            return self.execute(plan,preview,required=ARMS,verified=verified,rigid=separation is None)
        if op == 'release':
            arm,verified,preview = args
            if arm not in ARMS:
                raise ValueError('Expected left or right')
            anchor, = [a for a in ARMS if a != arm]
            plan = self.motion.plan(self.arms,{}, {arm:1.},self.remaining)
            return self.execute(plan,preview,required=[anchor],verified=verified)
        if op == 'route':
            poses,linear,exchange,preview = args
            plan = self._plan(poses,{},linear,preview,exchange)
            return self.execute(plan,preview)
        if op == 'act':
            poses,grips,linear,preview,wait = args
            if type(wait) is not int or not 0 <= wait <= 60 or (wait and (poses or grips)):
                raise ValueError('Use a separate wait of 1..60 steps')
            for opening in dict(grips or {}).values():
                check_opening(opening)
            plan = self._plan(poses or {},grips or {},linear,preview)
            return self.execute(plan,preview,wait=wait)
        raise ValueError('Unsupported operation')
