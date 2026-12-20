import json
import os
from dataclasses import dataclass
from time import perf_counter
import unittest

from simpleharness import r5


@dataclass
class Feedback:
    ok: bool = True
    reached: bool = False
    terminated: bool = True
    truncated: bool = False
    task: str = 'private'
    status: str = 'executing'


class Robot:
    def state(self):
        return Feedback()

    def move_to(self, xyz, arm, quat):
        self.move = (xyz, arm, quat)
        return Feedback()

    def gripper(self, arm, opening):
        self.grip = arm, opening
        return Feedback(reached=True)

    def move_synchronized(self, left, right):
        self.pair = left, right
        return Feedback()


class R5Tests(unittest.TestCase):
    def test_measured_arrival_and_public_state(self):
        robot = Robot()
        state = r5.dispatch(robot, 'state', [])
        self.assertTrue({'ok', 'task', 'terminated', 'truncated'}.isdisjoint(state))
        xyz = [0, 1, 2]
        result = r5.dispatch(robot, 'move', ['right', xyz, None])
        self.assertEqual(robot.move, (xyz, 'right', None))
        self.assertFalse(result['ok'])
        self.assertNotIn('terminated', result)
        self.assertTrue(r5.dispatch(robot, 'gripper', ['left', .3])['ok'])
        self.assertEqual(robot.grip, ('left', .3))
        goals = [[xyz, [1, 0, 0, 0]], [xyz, [0, 0, 1, 0]]]
        r5.dispatch(robot, 'sync', goals)
        self.assertEqual(robot.pair, tuple(goals))
        for name in ('artifact', 'solved', 'check_success', '__dict__'):
            with self.assertRaises(ValueError):
                r5.dispatch(robot, name, [])

    def test_rpc_limits(self):
        for msg, limit, error in [(b'{"a":1}', 100, EOFError), (b'abcdef', 3, ValueError),
                                  (b'{}\n', 0, ValueError), (b'1\n2\n', 10, json.JSONDecodeError)]:
            rd, wr = os.pipe()
            with os.fdopen(rd, 'rb') as src, os.fdopen(wr, 'wb') as dst:
                dst.write(msg)
                dst.close()
                with self.assertRaises(error):
                    r5.receive(src, perf_counter()+1, limit)
        rd, wr = os.pipe()
        with os.fdopen(rd, 'rb') as src, os.fdopen(wr, 'wb', 0) as dst:
            with self.assertRaises(TimeoutError):
                r5.receive(src, perf_counter()-1, 16)
            r5.send(dst, dict(code='a=1\nb=2'))
            self.assertEqual(r5.receive(src, perf_counter()+1, 100)['code'], 'a=1\nb=2')
