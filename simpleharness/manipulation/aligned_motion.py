"""Kinematic paths for the shared RGB policy. HexaShell is a runtime dependency."""
from dataclasses import dataclass
from hashlib import sha256
from importlib.util import find_spec
from itertools import product
from pathlib import Path as FilePath
import sys

import numpy as np

from simpleharness.manipulation import Path, RouteError, choose_route
from simpleharness.adapters.llm4robot.r5_kinematics import matrix, unit, rotation
from .x5 import ARMS, orientation, position, transform, resample
from .x5_motion import JointPlan
from simpleharness.feedback.grip import check_opening


IK_SHA256 = '3b2885e725b8df3425df8264ef3a5ea2373d8f11d210dbfaa95e06daa7eba852'


def motion_dependency():
    """The X5 policy interpreter has no system-wide HexaShell installation."""
    if find_spec('hexashell') is None:
        root = FilePath(__file__).resolve().parents[2]/'runs/robodojo340-20261220'
        ik = root/'hexashell/motion/ik.py'
        if not ik.is_file() or sha256(ik.read_bytes()).hexdigest() != IK_SHA256:
            raise RuntimeError('Missing pinned HexaShell v2. Provide its parent on PYTHONPATH')
        sys.path.append(str(root))
    from hexashell.motion import ik
    if sha256(FilePath(ik.__file__).read_bytes()).hexdigest() != IK_SHA256:
        raise RuntimeError('Unexpected HexaShell IK version for shared-v1')
    return ik


def target_rotation(value, current):
    if value is None:
        return current
    if np.asarray(value).shape == (4,):
        return matrix(value)
    return orientation(value)


def joint_observation(values, count=6):
    # Observation and command bounds differ. Do not clip or fabricate measurements.
    q = np.asarray(values, float)
    if q.shape != (count,) or not np.isfinite(q).all():
        raise ValueError(f'Expected {count} measured joint angles')
    return q


@dataclass
class Plan:
    actions: JointPlan
    targets: dict
    assignment: dict
    cost: float

    def summary(self):
        return dict(steps=self.actions.steps, poses=self.targets, assignment=self.assignment,
                    clearance_m=self.actions.clearance_m, cost=self.cost,
                    q={a:self.actions.joints[a][-1] for a in ARMS})


class HexaMotion:
    """Use the installed arm models, bounded IK and v2 timing without importing a policy."""

    def __init__(self, benchmark, table_z=None):
        ik = motion_dependency()
        from hexashell.motion.chain import ArmChain
        if benchmark == 'robotwin':
            from hexashell.benches.robotwin.rig import ROBOTWIN as rig
        elif benchmark == 'robodojo':
            from hexashell.motion.rig import ROBODOJO as rig
        else:
            raise ValueError('Unknown benchmark')
        if table_z is not None:
            rig = rig.on_table(table_z)
        self.chains = {a:ArmChain.for_arm(a, rig) for a in ARMS}
        self.ik = ik
        self.speed = ik.speed_named('v2')

    def _path(self, arm, q, pose, linear, empty):
        c = self.chains[arm]
        goal = transform(*pose)
        sol, tries = self.ik.solve(c, goal, q)
        # A distant target may be unreachable from seeds near the present posture.
        # Retry the same directed goal from the middle of the joint range.
        if not (sol.clear and sol.reached):
            center = (c.low+c.high)*.5
            for seed in (center, np.r_[q[0], center[1:-1], q[-1]]):
                candidate = self.ik.refine(c, goal, c.clip(seed))
                if candidate.clear and candidate.reached:
                    sol = candidate
                    break
                tries.append(candidate)
        if not (sol.clear and sol.reached):
            if any(t.reached and t.problems == ['fingertips into the table'] for t in tries):
                return None, 'fingertips_table'
            return None, 'collision' if any(t.reached for t in tries) else 'ik'
        path, _ = self.ik.line_path(c, q, sol.q, goal, self.speed)
        if path is None and not linear:
            path, _ = self.ik.swing_path(c, q, sol.q)
        if path is None:
            return None, 'path'
        steps = self.ik.actions_for(path, self.speed, empty=empty)
        return np.array([q, *(steps or [sol.q])]), None

    def samples(self, arm, path, times):
        chain = self.chains[arm]
        points = []
        for t in times:
            q = resample(path, t, 1)
            frames = chain.frames(q)
            xyz = np.array([f[:3,3] for f in frames])
            palm = frames[-1]
            tip = palm[:3,3] + chain.rig.tip_reach*palm[:3,0]
            xyz = np.vstack((xyz, tip))
            points.append(np.vstack((xyz, (xyz[1:]+xyz[:-1])*.5)))
        return np.asarray(points)

    def plan(self, arms, poses, grips, budget, *, linear=False, exchange=False,
             flip=True, clearance=.075):
        poses = dict(poses)
        grips = dict(grips)
        if not (set(poses) | set(grips)) <= set(ARMS):
            raise ValueError('Invalid arm')
        for opening in grips.values():
            check_opening(opening)
        if exchange and (len(poses) != 2 or grips or any(arms[a]['command']<.95 for a in ARMS)):
            raise ValueError('Exchange requires two open hands and two interchangeable targets')
        if not np.isfinite(clearance) or clearance < .075:
            raise ValueError('Minimum sampled inter-arm clearance is 75 mm')

        failures = {}

        def options(arm, target):
            rejected = set()
            state = arms[arm]
            q = joint_observation(state['q'], count=len(self.chains[arm].low))
            opening = state['command']
            empty = opening >= .95 and grips.get(arm, opening) >= .95
            grip_steps = int(np.ceil(abs(grips.get(arm,opening)-opening)/.18))
            if target is None:
                choices = [(np.stack([q,q]), None)]
            else:
                point, rot = target
                point = position(point)
                rotations = [target_rotation(rot, np.array(state['R']))]
                # Only a scalar closing axis is ambiguous. Full rotations are directed.
                if flip and empty and rot is not None and np.isscalar(rot):
                    rotations.append(rotations[0] @ np.diag([1.,-1.,-1.]))
                choices = []
                for r in rotations:
                    path, reason = self._path(arm, q, (point,r), linear, empty)
                    if path is not None:
                        choices.append((path,(point,r)))
                    else:
                        rejected.add(reason)
            chain = self.chains[arm]
            accepted = False
            for path, pose in choices:
                if not np.isfinite(path).all():
                    rejected.add('nonfinite')
                    continue
                excess = np.maximum(chain.low-path, path-chain.high)
                # Allow small tracking errors on entry. Never plan farther outside.
                if np.any(excess[1:] > np.maximum(excess[0],0)+1e-6):
                    rejected.add('joint_limit')
                    continue
                if np.max(abs(np.diff(path,axis=0))) > self.speed.joint_cruise+.005:
                    rejected.add('joint_speed')
                    continue
                def sample(times, path=path):
                    return self.samples(arm,path,times)
                cost = np.linalg.norm(np.diff(path,axis=0),axis=1).sum()
                accepted = True
                yield Path((path,pose), max(len(path)-1,grip_steps), float(cost), sample)
            if not accepted:
                failures.setdefault(arm,set()).update(rejected)

        try:
            route = choose_route(ARMS, {a:poses.get(a) for a in ARMS}, options,
                                 clearance_m=clearance, exchange=exchange, budget=budget)
        except RouteError as exc:
            if exc.reason != 'no_path' or not failures:
                raise
            detail = ', '.join(a+' '+ '/'.join(sorted(v)) for a,v in failures.items())
            raise RouteError('no_path',detail,failures) from exc
        count = route.steps
        paths, commands, selected = {}, {}, {}
        for a in ARMS:
            path, pose = route.paths[a].payload
            paths[a] = np.array([resample(path,i,count) for i in range(1,count+1)])
            start = arms[a]['command']
            commands[a] = np.linspace(start, grips.get(a,start), count+1)[1:]
            if pose is not None:
                selected[a] = pose
        actions = JointPlan(paths,commands,route.clearance_m)
        return Plan(actions,selected,route.assignment,route.cost)

    def suggest(self, arms, poses, budget, failure, *, linear=False):
        """Preview bounded staging alternatives. Never issue a command or change a loaded goal."""
        if not poses or any(arms[a]['command'] < .95 for a in poses):
            return None
        affected = failure.failures
        if failure.reason == 'clearance':
            affected = {a:{'clearance'} for a in poses}
        if not affected or not affected.keys() <= poses.keys():
            return None
        reasons = set.union(*affected.values())
        if reasons <= {'ik','fingertips_table'} and 'fingertips_table' in reasons:
            for mm in range(1,6):
                raised = dict(poses)
                for a,issues in affected.items():
                    if 'fingertips_table' in issues:
                        p,r = poses[a]
                        raised[a] = position(p)+[0,0,mm*.001],r
                try:
                    plan = self.plan(arms,raised,{},budget,linear=linear)
                except RouteError:
                    continue
                return dict(kind='raise',raise_mm=mm,linear=linear,**plan.summary())
        if reasons <= {'ik','clearance'}:
            alt = self.tilts(arms,poses,budget,(-5,5,-10,10,-20,20),
                             active=affected,linear=linear)
            if alt:
                return dict(kind='tilt',linear=linear,**alt)
        if not linear and reasons <= {'path','clearance','joint_speed'}:
            result = self.approaches(arms,poses,(.04,.08,.12),budget)
            if result['count']:
                return dict(kind='waypoint',**result['candidates'][0])
        return None

    def matches(self, arms, left, right, budget, *, limit=8, linear=False):
        if type(limit) is not int or not 1 <= len(left)*len(right) <= 64 or not 1 <= limit <= 64:
            raise ValueError('Use 1..64 contact pairs and results')
        found = []
        for i,j in product(range(len(left)),range(len(right))):
            try:
                plan = self.plan(arms, dict(left=left[i],right=right[j]), {}, budget,linear=linear)
            except ValueError:
                continue
            found.append(dict(i=i,j=j,left=i,right=j,**plan.summary()))
        return dict(count=len(found), candidates=sorted(found,key=lambda r:r['cost'])[:limit])

    def tilts(self, arms, targets, budget, angles, *, active=None, linear=False):
        """Offer explicit alternative orientations at fixed XYZ for open-hand staging."""
        if not targets or not set(targets) <= set(ARMS) or not 1 <= len(angles) <= 8:
            raise ValueError('Supply targets and 1..8 tilt angles')
        if any(arms[a]['command'] < .95 for a in targets):
            raise ValueError('Tilt search is only for open approaches')
        if not np.isfinite(angles).all() or np.max(np.abs(angles)) > 45:
            raise ValueError('Use degrees within +/-45')
        for deg in angles:
            options = {}
            for a,(point,rot) in targets.items():
                if active is not None and a not in active:
                    options[a] = [(point,rot)]
                    continue
                p = position(point)
                base = self.chains[a].rig.bases[a][0]
                radial = p-np.asarray(base)
                axis = np.cross([0.,0.,1.],radial)
                if np.linalg.norm(axis) < 1e-8:
                    return None
                r = target_rotation(rot,np.asarray(arms[a]['R']))
                tilted = rotation(axis,np.deg2rad(deg)) @ r
                choices = [tilted]
                if rot is not None and np.isscalar(rot):
                    choices.append(tilted @ np.diag([1.,-1.,-1.]))
                options[a] = [(p,v) for v in choices]
            found = []
            for poses in product(*options.values()):
                try:
                    found.append(self.plan(arms,dict(zip(options,poses)),{},budget,linear=linear))
                except ValueError:
                    continue
            if found:
                return dict(tilt_deg=deg,**min(found,key=lambda plan:plan.cost).summary())
        return None

    def approaches(self, arms, targets, distances, budget):
        """Preview one- or two-arm pregrasp AND straight descent, without changing contact."""
        if not targets or not set(targets) <= set(ARMS) or not 1 <= len(distances) <= 12:
            raise ValueError('Supply targets and 1..12 approach distances')
        if any(arms[a]['command'] < .95 for a in targets):
            raise ValueError('Open approaching grippers first')
        found = []
        for d in distances:
            if not .01 <= d <= .30:
                raise ValueError('Expected 10..300 mm offsets')
            pre = {}
            for a,(point,rot) in targets.items():
                r = target_rotation(rot,np.asarray(arms[a]['R']))
                pre[a] = (position(point)-d*r[:,0],rot)
            try:
                first = self.plan(arms,pre,{},budget)
                state = dict(arms)
                directed = {}
                for a,(p,r) in first.targets.items():
                    state[a] = dict(arms[a],q=first.actions.joints[a][-1],xyz=p,R=r)
                    directed[a] = targets[a][0],r
                second = self.plan(state,directed,{},budget-first.actions.steps,linear=True)
            except ValueError:
                continue
            found.append(dict(distance=d,pre=first.targets,contact=second.targets,
                              steps=first.actions.steps+second.actions.steps,
                              cost=first.cost+second.cost))
        return dict(count=len(found),candidates=sorted(found,key=lambda row:row['cost']))

    def turn(self, arms, arm, pivot, axis, deg, rise, budget, tolerance):
        if arm not in ARMS or not np.isfinite([deg,rise,tolerance]).all() or not (
                0 < abs(deg) <= 180 and 0 < tolerance <= .02 and abs(rise) <= .2):
            raise ValueError('Invalid turn, rise or tolerance')
        start = arms[arm]
        p, r = position(start['xyz']), np.asarray(start['R'])
        axis, pivot = unit(axis), position(pivot)
        center = pivot + axis @ (p-pivot)*axis
        marker = r.T @ (center-p)
        state = dict(arms)
        segments = []
        peak = 0.
        for t in np.linspace(0,1,int(np.ceil(abs(deg)/8))+1)[1:]:
            dr = rotation(axis,np.deg2rad(t*deg))
            goal = center + dr @ (p-center) + axis*(rise*t), dr @ r
            part = self.plan(state,{arm:goal},{},budget,linear=True,flip=False)
            for q in part.actions.joints[arm]:
                tcp = self.chains[arm].grasp_pose(q)
                delta = tcp[:3,3]+tcp[:3,:3] @ marker-center
                peak = max(peak,float(np.linalg.norm(delta-axis*(axis@delta))))
            if peak > tolerance:
                raise ValueError('Predicted radial error exceeds turn tolerance')
            budget -= part.actions.steps
            state[arm] = dict(start,q=part.actions.joints[arm][-1],xyz=goal[0],R=goal[1])
            segments.append(part)
        def join(field):
            return {a:np.concatenate([getattr(s.actions,field)[a] for s in segments]) for a in ARMS}
        path = JointPlan(join('joints'),join('commands'),min(s.actions.clearance_m for s in segments))
        return Plan(path,part.targets,part.assignment,sum(s.cost for s in segments)), peak
