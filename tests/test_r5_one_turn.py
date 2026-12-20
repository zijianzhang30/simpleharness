import math
import unittest
from tools.llm4robot.score_one_turn import score


def metrics(angle):
    return dict(metrics=dict(criteria=dict(relative_turn_rad=angle, relative_rise_m=.0015,
                                           nut_detached=False)))


def receipt(angle):
    return dict(task_id='L3-02', status='finished', evaluation_validity='valid',
                task_evaluated=True, assessment=metrics(angle), success=False)


def events(*angles):
    for step, value in enumerate(angles, 1):
        yield dict(event='decision', step=step)
        yield dict(event='physics', evaluation=metrics(value))


class OneTurnTests(unittest.TestCase):
    def test_signed_native_progress(self):
        for a in [-7., 0., math.radians(313.05), math.nextafter(math.tau, 0)]:
            self.assertFalse(score(receipt(a), events(3., 1., 5., a))['one_turn_success'])
        row = score(receipt(math.tau), events(-1., math.tau))
        self.assertTrue(row['one_turn_success'])
        self.assertTrue(row['final_one_turn'])
        self.assertFalse(row['native_success'])
        self.assertEqual(row['first_crossing_decision'], 2)

    def test_crossing_then_backslide(self):
        row = score(receipt(6.), events(5., 6.4, 6.))
        self.assertTrue(row['one_turn_success'])
        self.assertFalse(row['final_one_turn'])
        self.assertIsNone(score(receipt(6.))['one_turn_success'])

    def test_reject_invalid_or_inconsistent_records(self):
        for record in [dict(receipt(0),task_id='L3-03'),dict(receipt(0),evaluation_validity='invalid'),
                       receipt(float('nan')),receipt(7.)]:
            with self.assertRaises(ValueError):
                score(record, events(0))
        with self.assertRaises(ValueError):
            score(receipt(0), [])
