"""No simulator, model or task state required."""
from types import SimpleNamespace
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest

import numpy as np

from simpleharness.adapters.libero.joint_review import straight_segment_risk
from simpleharness.manipulation.joint_margin import predict_limit
from experiments.libero_joint_review import review, summarize


class JointMarginTest(unittest.TestCase):
    def setUp(self):
        self.q = np.zeros(6)
        self.bounds = np.ones(6)
        self.zero = np.zeros(3)

    def risk(self, shift, turn, jac=lambda q: np.eye(6)):
        return predict_limit(self.q, -self.bounds, self.bounds, jac, shift, turn)

    def test_linear_angular_and_direction(self):
        self.q[1] = -.98
        self.q[5] = .94
        start = self.q.copy()
        event = self.risk([0., -.06, 0.], self.zero)
        self.assertEqual((event.joint_1based, event.side, event.fraction), (2, 'lower', .5))
        event = self.risk(self.zero, [0., 0., .2])
        self.assertEqual((event.joint_1based, event.side), (6, 'upper'))
        self.assertIsNone(self.risk([0., .06, 0.], [0., 0., -.2]))
        np.testing.assert_array_equal(self.q, start)

    def test_relinearizes_and_handles_singular_geometry(self):
        samples = []
        def jac(q):
            samples.append(q.copy())
            return np.diag([1., 0., 0., 0., 0., 0.])
        self.assertIsNone(self.risk([.04, 0., 0.], self.zero, jac))
        self.assertEqual(len(samples), 3)
        self.assertGreater(samples[-1][0], samples[0][0])

    def test_reject_invalid_inputs(self):
        for v in ([0, 0], [float('nan'), 0, 0], [1e6, 0, 0]):
            with self.assertRaises(ValueError):
                self.risk(v, self.zero)
        with self.assertRaises(ValueError):
            self.risk(self.zero, self.zero, lambda q: np.zeros((7, 6)))

    def test_panda_missing_or_partial_command(self):
        state = SimpleNamespace(joint_pos=None)
        self.assertIsNone(straight_segment_risk(state, self.zero))
        state.joint_pos = [0, -.16, 0, -2.44, 0, 2.22, .78]
        self.assertIsNone(straight_segment_risk(state, [0.]*5))
        state.eef_pos = [.1, .2, 1.]
        state.eef_quat = [1., 0., 0., 0.]
        self.assertIsNone(straight_segment_risk(state, state.eef_pos))
        self.assertIsNone(straight_segment_risk(state, [*state.eef_pos, 0., 0., 0.]))

    def test_rollout_uses_present_branch_and_not_future_state(self):
        state = dict(eef_pos=[0., 0., 0.], eef_quat=[1., 0., 0., 0.],
                     joint_pos=[0, -.16, 0, -2.44, 0, 2.22, .78])
        target = [0., 0., 0., 0., -.95*np.pi, 0.]
        opposite = [0., 0., 0., 0., .95*np.pi, 0.]
        self.assertIsNone(straight_segment_risk(SimpleNamespace(**state), opposite))
        events = [dict(event='frame', id=0, state=state),
                  dict(event='transition', action='gripper', steps=4),
                  dict(event='transition', action='move', steps=17, before=0,
                       status='reached', target=target),
                  dict(event='transition', action='move', steps=9, before=0,
                       status='stalled', target=target)]
        cells = [dict(op='move', step=start, value=dict(steps_used=duration),
                      args=['arm', target, None, 'pose', 1., via])
                 for start, duration, via in [(4, 17, []), (21, 9, [opposite])]]
        with TemporaryDirectory() as tmp:
            for name, rows in [('events', events), ('cells', cells)]:
                (Path(tmp)/(name+'.jsonl')).write_text(''.join(json.dumps(x)+'\n' for x in rows))
            rows = list(review(Path(tmp)))
        self.assertEqual(len(rows), 1)
        self.assertEqual((rows[0]['joint'], rows[0]['side'], rows[0]['start']), (7, 'upper', 4))
        self.assertEqual(summarize(rows)['warning_statuses'], {'reached': 1})
