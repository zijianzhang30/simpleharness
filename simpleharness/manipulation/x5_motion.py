"""Synchronized joint trajectories from the two measured arm configurations."""
from dataclasses import dataclass

import numpy as np

from simpleharness.manipulation import Hand, Path as Candidate, choose_route, translate
from .x5 import ARMS, fingertip, orientation, plan, position, resample


@dataclass
class JointPlan:
    joints: dict
    commands: dict
    clearance_m: float

    @property
    def steps(self):
        return len(self.joints['left'])


class Motion:
    """Plan from measured joints and applied openings. Commands never imply a grasp."""

    def __init__(self, chains, clearance_m=.075):
        self.chains = chains
        self.clearance_m = clearance_m

    def state(self, arm, joints):
        c = self.chains[arm]
        q = np.asarray(joints, float)
        if q.shape != (6,) or not np.isfinite(q).all() or np.any((q < c.low) | (q > c.high)):
            raise ValueError('Invalid joint observation')
        return dict(joints=q, flange=c.flange(q), tcp_offset=c.tcp_offset)

    def preview(self, joints, openings, poses, *, grips=None, linear=False,
                budget=None, wrist_flip=False, joint_targets=None):
        """poses maps arm to (XYZ, rotation matrix). Absent arms hold still."""
        grips = grips or {}
        joint_targets = joint_targets or {}
        if (set(joints) != set(ARMS) or set(openings) != set(ARMS)
                or (set(poses) | set(grips) | set(joint_targets)) - set(ARMS)
                or set(poses) & set(joint_targets)):
            raise ValueError('Invalid arm assignment')
        if any(not 0 <= g <= 1 for g in (*openings.values(), *grips.values())):
            raise ValueError('Opening must be in [0,1]')
        start = {a: self.state(a, joints[a]) for a in ARMS}
        lengths = {a: int(np.ceil(abs(grips.get(a, g)-g)/.18)) for a, g in openings.items()}

        def candidates(a, target):
            chain = self.chains[a]
            q = start[a]['joints']
            if target is None:
                goal = self.state(a, joint_targets.get(a, q))['joints']
                steps = max(1, int(np.ceil(np.max(np.abs(goal-q))/.105)))
                options = [np.linspace(q, goal, steps+1)]
            else:
                point, rot = target
                point = position(point)
                if rot is not None:
                    rot = orientation(rot)
                rotations = [rot]
                if wrist_flip and rot is not None:
                    rotations.append(rot @ np.diag([1., -1., -1.]))
                options = []
                for rotation in rotations:
                    try:
                        options.append(plan(chain, start[a], (point, rotation), linear))
                    except ValueError:
                        continue
            for path in options:
                def samples(times, path=path):
                    return np.array([chain.points(resample(path, t, 1)) for t in times])

                cost = np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
                yield Candidate(path, max(lengths[a], len(path)-1), float(cost), samples)

        # Include the stationary arm when checking sampled inter-arm clearance.
        route = choose_route(ARMS, {a: poses.get(a) for a in ARMS}, candidates,
                             clearance_m=self.clearance_m, budget=budget)
        count = route.steps
        paths = {a: np.array([resample(route.paths[a].payload, i, count)
                              for i in range(1, count+1)]) for a in ARMS}
        commands = {a: np.linspace(g, grips.get(a, g), count+1)[1:] for a, g in openings.items()}
        return JointPlan(paths, commands, route.clearance_m)

    def carry(self, joints, openings, center, separation=None, *, budget=None):
        hands = {a: Hand(fingertip(self.state(a, joints[a])), None, None, measured=False)
                 for a in ARMS}
        targets = translate(hands, center, separation)
        return self.preview(joints, openings, {a: (v, None) for a, v in targets.items()},
                            linear=True, budget=budget)
