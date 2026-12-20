from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from simpleharness.advisor import CellAdvisor


def packet(*statuses, terminated=False, truncated=False, left=20):
    step = len(statuses)
    transitions = [dict(id=i, action="move", status=status, steps=1, error=None,
                        control_steps_left=left + step - i - 1, terminated=False, truncated=False)
                   for i, status in enumerate(statuses)]
    if transitions:
        transitions[-1].update(terminated=terminated, truncated=truncated)
    return dict(state=dict(step=step, terminated=terminated, truncated=truncated),
                frames=[2 * step, 2 * step + 1], transitions=transitions[-5:])


class CellAdvisorTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.calls = []

        def planner(snapshot, cancel, deadline):
            self.calls.append(snapshot)
            yield "Check "
            yield "alignment."

        self.advisor = CellAdvisor(planner, Path(folder.name), str.encode)
        self.views = ["fixed", "wrist", "old fixed", "old wrist"]
        self.plan = self.advisor.initial("Move the mug", packet(), (b"initial fixed", b"initial wrist"))

    def test_initial_and_recovery_use_current_image_pair(self):
        self.assertEqual(self.plan, "Check alignment.")
        text, images = self.calls[0]
        self.assertIn("Move the mug", text)
        self.assertEqual(tuple(images), (b"initial fixed", b"initial wrist"))
        advice = self.advisor.recovery(packet("stalled", "not_reached"), self.views)
        self.assertEqual(advice, "Check alignment.")
        self.assertEqual(tuple(self.calls[1][1]), (b"fixed", b"wrist"))

    def test_failures_count_once_and_reset_after_advice(self):
        for count, expected in [(1, False), (1, False), (2, True), (2, False),
                                (3, False), (4, True), (5, False), (6, False)]:
            advice = self.advisor.recovery(packet(*(["stalled"] * count)), self.views)
            self.assertEqual(advice, self.plan if expected else None, count)
        self.assertEqual(len(self.calls), 3)

    def test_reached_resets_streak(self):
        self.assertIsNone(self.advisor.recovery(packet("stalled"), self.views))
        history = ("stalled", "reached", "not_reached")
        self.assertIsNone(self.advisor.recovery(packet(*history), self.views))
        self.assertEqual(self.advisor.recovery(packet(*history, "stalled"), self.views), self.plan)

    def test_no_recovery_at_end_or_without_control_steps(self):
        for count, stop in enumerate([dict(terminated=True), dict(truncated=True), dict(left=0)], start=2):
            with self.subTest(stop=stop):
                end = packet(*(["stalled"] * count), **stop)
                self.assertIsNone(self.advisor.recovery(end, self.views))
        self.assertEqual(len(self.calls), 1)
