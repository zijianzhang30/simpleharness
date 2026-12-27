"""Relative arc in the measured frame of the other wrist. No object state."""
import numpy as np
if __package__:
    from .r5_kinematics import Reach, matrix, quaternion, unit, forward, rotation
    from .r5_dual import prepare
    from .r5_constraint import _point
else:
    from r5_kinematics import Reach, matrix, quaternion, unit, forward, rotation
    from r5_dual import prepare
    from r5_constraint import _point


GUIDE = """
For loaded relative rotation use robo.turn(arm,pivot,axis,deg,rise=0.,
tolerance=.002,execute=False). The other hand holds still. Signed deg in
(-180,180) about a measured world line, rise is TOTAL signed axial travel
in metres. Preview returns a dict (passed, segments, reason on failure).
Repeat with execute=True to move only arm, correcting the next target for
measured drift of the other wrist. Check ok, completed, relative_tcp_deg
and reason. Stop and visually recheck on drift, contact change or rejection.
Wrist motion does NOT measure object rotation. Slip may consume the stroke.
Before grasping, robo.turn_options(arm,poses,pivot,axis,deg,rise=0.,
tolerance=.002) ranks proposed (xyz,wxyz) starts for the same
stroke with the OTHER arm at its current pose. Returns a list of dicts
(index,segments,peak_m,margin_rad); empty means revise proposals. Try
aligning the wrist roll axis with the motion axis and comparing starting
rolls to leave useful travel. Estimates omit scene, full links and slip.
"""


def angle(r):
    return float(np.degrees(np.arccos(np.clip((np.trace(r)-1)/2,-1.,1.))))


class Stroke:
    def __init__(self, state, geometry, arm, pivot, axis, deg, rise, tolerance):
        self.arm = arm
        self.other = {'left':'right','right':'left'}[arm]
        self.fixed = Reach(state,self.other)
        self.active = Reach(state,arm)
        self.geometry = geometry
        self.axis = unit(axis)
        self.deg, self.rise, self.tol = map(float,(deg,rise,tolerance))
        if not (0 < abs(self.deg) < 180 and np.isfinite(self.rise)
                and np.isfinite(self.tol) and self.tol > 0):
            raise ValueError('invalid angle, axial travel or tolerance')
        pivot = _point(pivot)
        self.center = pivot + self.axis*((self.active.pos-pivot) @ self.axis)
        self.marker = self.active.r.T @ (self.center-self.active.pos)

    def frame(self, state):
        fixed = Reach(state,self.other)
        dr = fixed.r @ self.fixed.r.T
        return dr, fixed.pos-dr @ self.fixed.pos

    def target(self, frame, t):
        r,x = frame
        p,q = self.active.arc(self.center,self.axis,t*self.deg,t*self.rise)
        return x+r@p, quaternion(r@matrix(q))

    def leg(self,state,reach,frame,t):
        p,q = self.target(frame,t)
        _,check = prepare(self.geometry,state,'move',[self.arm,p,q],False)
        if not check['passed']:
            return None, ','.join(check['reasons'])
        goal = reach.check(p,q)
        if goal is None:
            return None,'ik'
        dr,x = frame
        center,axis = x+dr@self.center,dr@self.axis
        peak = 0.
        n = max(8,int(np.ceil(np.max(abs(goal-reach.joints))/.045)))
        previous = None
        for j in np.linspace(reach.joints,goal,n+1):
            v,r = forward(j)
            delta = reach.base + reach.base_r@(v+r@self.marker)-center
            peak = max(peak,float(np.linalg.norm(delta-axis*(axis@delta))))
            # A wrist flip can have zero radial error while reversing the turn.
            moved = dr.T@reach.base_r@r@self.active.r.T
            if np.linalg.norm(moved@self.axis-self.axis) > .09:
                return None,'axis_deviation'
            skew = [moved[2,1]-moved[1,2],moved[0,2]-moved[2,0],moved[1,0]-moved[0,1]]
            phi = np.degrees(np.arctan2(self.axis@skew,np.trace(moved)-1))
            if previous is not None and abs(phi-previous)>180:
                return None,'wrist_wrap'
            previous = phi
        if peak > self.tol:
            return None,'radial_tolerance'
        return (p,q,goal,peak),None

    def preview(self,state):
        reach = Reach(state,self.arm)
        frame = self.frame(state)
        reason = 'decision_budget'
        remaining = state.get('max_decisions', 60) - state['decisions']
        for count in range(1,min(12,remaining)+1):
            peak = 0.
            reach.joints = self.active.joints
            margin = float(2.5-max(abs(reach.joints)))
            for i in range(1,count+1):
                leg,reason = self.leg(state,reach,frame,i/count)
                if reason:
                    break
                _,_,reach.joints,error = leg
                peak = max(peak,error)
                margin = min(margin,float(2.5-max(abs(reach.joints))))
            else:
                return dict(passed=True,segments=count,peak_m=peak,margin_rad=margin)
            if i==count and reason in ('left_ik','right_ik','hand_clearance'):
                break
        return dict(passed=False,segments=0,reason=reason)

    def feedback(self,state,t):
        dr,x = self.frame(state)
        wrist = Reach(state,self.arm)
        rel = dr.T@wrist.r@self.active.r.T
        skew = [rel[2,1]-rel[1,2],rel[0,2]-rel[2,0],rel[1,0]-rel[0,1]]
        phi = np.degrees(np.arctan2(self.axis@skew,np.trace(rel)-1))
        delta = dr.T@(wrist.pos+wrist.r@self.marker-x)-self.center
        rise = delta@self.axis
        error = angle(rel@rotation(self.axis,-np.radians(t*self.deg)))
        return dict(relative_tcp_deg=float(phi),relative_tcp_rise_m=float(rise),
                    radial_m=float(np.linalg.norm(delta-rise*self.axis)),
                    anchor_drift_m=float(np.linalg.norm(x+dr@self.center-self.center)),
                    anchor_deg=angle(dr),orientation_error_deg=error)


def bind_turn(robo,geometry,log):
    def options(arm,poses,pivot,axis,deg,rise=0.,tolerance=.002):
        s = robo.state()
        reach = Reach(s,arm)
        rows = []
        for i,(p,q) in enumerate(poses):
            j = reach.check(p,q)
            if j is None or not prepare(geometry,s,'move',[arm,p,q],False)[1]['passed']:
                continue
            virtual = dict(s,tcp={**s['tcp'],arm:dict(xyz=p,quat_wxyz=q)},
                           joints_rad={**s['joints_rad'],arm:j})
            info = Stroke(virtual,geometry,arm,pivot,axis,deg,rise,tolerance).preview(virtual)
            if info['passed']:
                rows.append(dict(info,index=i))
        return sorted(rows,key=lambda r:(r['segments'],-r['margin_rad'],r['peak_m']))

    missing = ...
    def turn(arm,pivot,axis,deg,rise=0.,tolerance=.002,execute=missing,*,preview=missing):
        if preview is not missing:
            if type(preview) is not bool or execute is not missing:
                raise ValueError('Supply one boolean mode: preview or execute')
            execute = not preview
        elif execute is missing:
            execute = False
        if type(execute) is not bool:
            raise ValueError('execute must be boolean')
        s = robo.state()
        stroke = Stroke(s,geometry,arm,pivot,axis,deg,rise,tolerance)
        info = dict(stroke.preview(s),completed=0,arm=arm,deg=float(deg))
        log(dict(info,op='turn_plan',execute=execute))
        if not execute or not info['passed']:
            return dict(info,ok=False) if execute else info
        info['ok'] = False
        initial = s['opening']
        for i in range(1,info['segments']+1):
            t = i/info['segments']
            leg,reason = stroke.leg(s,Reach(s,arm),stroke.frame(s),t)
            if reason:
                info['reason'] = reason
                break
            receipt = robo.move(arm,*leg[:2])
            s = robo.state()
            info.update(stroke.feedback(s,t))
            if not receipt.ok:
                info['reason'] = receipt.status
            else:
                info['completed'] += 1
                if any(abs(s['opening'][a]-v)>.045 or .03<v<.45 and s['opening'][a]<=.03
                       for a,v in initial.items()):
                    info['reason'] = 'jaw_change'
                elif info['anchor_drift_m']>.005 or info['anchor_deg']>3:
                    info['reason'] = 'anchor_drift'
                elif (info['radial_m']>stroke.tol or info['orientation_error_deg']>4 or
                      abs(info['relative_tcp_rise_m']-t*stroke.rise)>stroke.tol):
                    info['reason'] = 'relative_deviation'
            log(dict(info,op='turn_step'))
            if 'reason' in info:
                break
        else:
            info['ok'] = True
        log(dict(info,op='turn_result'))
        return info

    robo.turn_options,robo.turn = options,turn
