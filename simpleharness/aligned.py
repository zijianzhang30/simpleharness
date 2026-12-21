"""One episode of public, RGB-only dual-arm control. The native client owns scoring."""
import numpy as np

from .aligned_motion import HexaMotion, joint_observation
from .aligned_vision import Vision
from .manipulation import Hand
from .feedback import Feedback
from .r5_kinematics import quaternion, unit
from .r5_regrasp import refine_axis
from .stereo import table_height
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


class Controller:
    def __init__(self, source, benchmark, backend=None):
        if benchmark not in ('robotwin','robodojo'):
            raise ValueError('Unknown platform')
        self.source, self.benchmark = source, benchmark
        self.vision = Vision(getattr(source,'camera_source',
                             'simulator' if benchmark=='robotwin' else 'benchmark_config_and_urdf'))
        self.feedback = Feedback()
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
        if self.frame is not None and hasattr(self.source,'proprio'):
            joints, commands, gaps = self.source.proprio()
        else:
            joints, commands, gaps, images, cameras = self.source._read()
            self.vision.update(self.source.step,images,cameras)
        if self.frame is None:
            self.table = dict(z=.765,method='benchmark_config')
            if self.benchmark == 'robotwin':
                self.table = (table_height(images,cameras,far_y=.35) if 'head' in cameras
                              else dict(method='unknown',z=None))
                if self.table['z'] is not None and not .70 <= self.table['z'] <= .745:
                    self.table = dict(method='unknown',z=None,reason='outside_workspace_range')
            if self.motion is None:
                self.motion = HexaMotion(self.benchmark,self.table['z'])
        self.arms, self.hands = {}, {}
        for a in ARMS:
            q = joint_observation(joints[a])
            pose = self.motion.chains[a].grasp_pose(q)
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

    def capture(self):
        self.refresh()
        if self.vision.step != self.frame:
            self.vision.update(self.frame,*self.source.capture())
        return self.vision.images

    def state(self):
        self.refresh()
        return dict(self.arms,step=self.frame,remaining=self.remaining,table=self.table,
                    head_source=self.vision.source,**self.feedback.state(self.hands))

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
        if preview:
            return dict(plan.summary(),steps=count,requires_support=list(required))
        self.feedback.support(self.hands,required,verified)
        before, ref = self.hands, relative(self.arms)
        stopped = None
        lag_steps, peak_lag, peak_radial = 0, 0., 0.
        if axis_guard is not None:
            active,pivot,axis,tolerance = axis_guard
            direction = unit(axis)
            initial = self.arms[active]
            offset = initial['R'].T @ (np.asarray(pivot)-initial['xyz'])
        for i in range(count):
            if self.source.over:
                raise RuntimeError('Unexpected terminal state')
            self.source._send(plan.actions,0 if wait else i)
            if self.source.step != start+i+1:
                raise RuntimeError('Unexpected native action count')
            if self.source.over or self.remaining <= 0:
                return dict(ended=True,steps_used=i+1)
            self.refresh()
            lag = max(float(np.max(abs(self.arms[a]['q']-plan.actions.joints[a][0 if wait else i])))
                      for a in ARMS)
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
                break
        errors = {a:float(np.linalg.norm(p-self.arms[a]['xyz'])) for a,(p,r) in plan.targets.items()}
        angles = {a:angle(r,self.arms[a]['R']) for a,(p,r) in plan.targets.items()}
        if any(e >= .012 for e in errors.values()) or any(d >= 6 for d in angles.values()):
            stopped = stopped or 'tcp_error'
        changed = self.feedback.update(self.frame,self.hands,before,stopped)
        return dict(ok=not stopped,error_m=errors,error_deg=angles,steps_used=self.frame-start,
                    stopped=stopped,grip=changed,state=self.state(),assignment=plan.assignment,
                    peak_joint_error_rad=peak_lag,final_joint_error_rad=lag,
                    measured_radial_m=peak_radial if axis_guard is not None else None)

    def dispatch(self, op, args):
        self.refresh()
        if op in ('locate','track','region','image','camera','landmark','fit_head'):
            self.capture()
        vision = self.vision
        if op == 'state':
            return self.state()
        if op == 'image':
            return vision.images[args[0]]
        if op == 'camera':
            cam = vision.cameras[args[0]]
            k = cam.intrinsics
            return dict(fx=k[0,0],fy=k[1,1],center=k[:2,2],
                        pose=cam.camera_to_world @ np.diag([1.,-1.,-1.,1.]))
        if op in ('locate','track','region'):
            return getattr(vision,op)(*args)
        if op == 'landmark':
            arm,pixel,check = args
            return vision.landmark(self.arms[arm]['xyz'],pixel,check)
        if op == 'fit_head':
            return vision.fit_head()
        if op == 'refine_axis':
            return refine_axis(*args)
        if op == 'tilts':
            poses,angles = args
            return self.motion.tilts(self.arms,poses,self.remaining,angles)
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
            anchor, = [a for a in ARMS if a != arm]
            plan = self.motion.plan(self.arms,{}, {arm:1.},self.remaining)
            return self.execute(plan,preview,required=[anchor],verified=verified)
        if op == 'route':
            poses,linear,exchange,preview = args
            plan = self.motion.plan(self.arms,poses,{},self.remaining,linear=linear,exchange=exchange)
            return self.execute(plan,preview)
        if op == 'act':
            poses,grips,linear,preview,wait = args
            if type(wait) is not int or not 0 <= wait <= 60 or (wait and (poses or grips)):
                raise ValueError('Use a separate wait of 1..60 steps')
            plan = self.motion.plan(self.arms,poses or {},grips or {},self.remaining,linear=linear)
            return self.execute(plan,preview,wait=wait)
        raise ValueError('Unsupported operation')
