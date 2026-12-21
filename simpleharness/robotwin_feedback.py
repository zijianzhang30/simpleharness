"""Optional RoboTwin adapter for the shared RGB and manipulation algorithms."""
import math
import numpy as np

from .geometry import Camera
from .manipulation import Path, choose_route, grip_status, translate
from .observation_adapters import robotwin_hands
from .robotwin import ARMS, Controller, plan, resample
from .stereo import locate, table_height


def cameras_from_capture(capture):
    """SAPIEN graphics frames to optical frames (x right, y down, z forward)."""
    cameras = {}
    for name, image in capture['images'].items():
        data = capture['cameras'][name]
        u, v = data['center']
        k = [[data['focal'], 0, u-.5], [0, data['focal_y'], v-.5], [0, 0, 1]]
        cameras[name] = Camera(k, data['pose'] @ np.diag([1., -1., -1., 1.]),
                               image.shape[1], image.shape[0])
    return cameras


class FeedbackController(Controller):
    """Optional controller. Camera metadata and workspace dimensions belong to the adapter."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        capture = self.capture()
        self.table = table_height(capture['images'], cameras_from_capture(capture), far_y=.35)
        self.last_event = None

    def state(self):
        state = super().state()
        hands = robotwin_hands(state)
        state['table'] = self.table
        state['grip'] = {a: grip_status(h, .004) for a, h in hands.items()}
        state['last_event'] = self.last_event
        return state

    def act(self, *args, **kwargs):
        before = robotwin_hands(super().state())
        result = super().act(*args, **kwargs)
        if 'state' in result:
            self._feedback(before, result)
        return result

    def _feedback(self, before, result):
        after = robotwin_hands(result['state'])
        changed = {a: grip_status(h, .004, before[a], .012) for a, h in after.items()}
        problems = {a: status for a, status in changed.items()
                    if status in ('empty_or_lost', 'gap_decreased')}
        if not result['ok']:
            problems['motion'] = result.get('stopped', 'check_tcp_error')
        if problems:
            self.last_event = dict(step=self.sim.step, signals=problems)
        result['state']['last_event'] = self.last_event

    def _options(self, arm, target, current, linear, flip):
        chain = self.chains[arm]
        point, rot = target
        rotations = [rot]
        if flip and rot is not None and np.isscalar(rot):
            rotations.append(float(rot) + math.pi)
        for angle in rotations:
            pose = (point, angle)
            try:
                path = plan(chain, current, pose, linear)
            except ValueError:
                continue

            def sample(times, path=path):
                frames = [chain.flange(resample(path, t, 1)) for t in times]
                return np.array([[f[:3, 3] + d*f[:3, 0] for d in (.0, .07, .143)] for f in frames])

            cost = np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
            yield Path((path, pose), len(path)-1, float(cost), sample)

    def route(self, poses, linear=False, exchange=False, preview=True, carry=False):
        if not isinstance(poses, dict) or not poses or not set(poses) <= set(ARMS):
            raise ValueError('expected arm names mapped to (point, rotation)')
        initial = self.sim.proprio()
        start = self.sim.step
        before = robotwin_hands(super().state())
        if exchange and any(h.squeezing for h in before.values()):
            raise ValueError('do not reassign a grasped object')
        if carry and any(grip_status(h, .004) != 'possible_contact' for h in before.values()):
            raise ValueError('check each grasp visually before carrying')
        targets = {a: poses[a] for a in ARMS if a in poses}

        def preview_arm(arm, pose):
            return self._options(arm, pose, initial[arm], linear, not before[arm].squeezing)

        route = choose_route(targets, targets, preview_arm, clearance_m=.075,
                             exchange=exchange, budget=self.horizon-start)
        paths = {a: p.payload[0] for a, p in route.paths.items()}
        selected = {a: p.payload[1] for a, p in route.paths.items()}
        info = dict(assignment=route.assignment, poses=selected, clearance_m=route.clearance_m)
        if preview:
            return dict(steps=route.steps, **info)

        def stop(state):
            for arm, hand in robotwin_hands(state).items():
                signal = grip_status(hand, .004, before[arm], .012)
                if signal != 'possible_contact':
                    return f'{arm}: {signal}'

        result = self.execute_paths(initial, start, paths, selected, {}, stop=stop if carry else None)
        self._feedback(before, result)
        return dict(result, **info)

    def dispatch(self, op, args):
        if op == 'route':
            poses, linear, exchange, preview = args
            return self.route(poses, linear, exchange, preview)
        if op == 'carry':
            center, separation, preview = args
            goals = translate(robotwin_hands(super().state()), center, separation)
            return self.route({a: (p, None) for a, p in goals.items()}, True, False, preview, True)
        if op == 'locate':
            source, pixel, z, pair = args
            shot = self.capture()
            return locate(shot['images'], cameras_from_capture(shot), source, pixel, z=z, pair=pair)
        if op == 'camera':
            data = super().dispatch(op, args)
            data['center'] = (np.asarray(data['center']) - .5).tolist()
            return data
        return super().dispatch(op, args)
