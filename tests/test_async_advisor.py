"""Control when the advisor replies, independently of Cell feedback."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest

from simpleharness.advisor import AsyncCellAdvisor
from test_advisor import packet


class GatedPlanner:
    model = "fake"

    def __init__(self):
        self.calls = []
        self.started = Event()
        self.release = Event()
        self.fail = False
        self.wait_for_initial_cancel = False
        self.cancelled = self.timed_out = self.busy = self.closed = False

    def __call__(self, snapshot, cancel, deadline):
        self.calls.append(snapshot)
        self.busy = True
        try:
            yield "Suggestion "
            self.started.set()
            if self.wait_for_initial_cancel and len(self.calls) == 1:
                self.cancelled = cancel.wait(2)
                return
            if not self.release.wait(2):
                self.timed_out = True
                raise TimeoutError("Cell execution waited for the planner")
            self.release.clear()
            if self.fail:
                raise RuntimeError("planner disconnected")
            yield str(len(self.calls))
        finally:
            self.busy = False

    def close(self):
        self.closed = True
        self.busy_at_close = self.busy


class AsyncAdvisorTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.planner = GatedPlanner()
        self.advisor = AsyncCellAdvisor(self.planner, Path(folder.name), bytes)
        self.views = [bytearray(x) for x in (b"fixed", b"wrist", b"old fixed", b"old wrist")]

    def tearDown(self):
        self.planner.release.set()
        self.advisor.close()
        self.assertFalse(self.planner.timed_out)

    def start(self):
        self.assertEqual(self.advisor.initial("Move the mug", packet(), (b"a", b"b")), "")
        self.assertTrue(self.planner.started.wait(2))
        self.assertFalse(self.advisor.pending.future.done())

    def complete(self):
        # Only the test waits. In production, feedback polls the finished result.
        self.planner.release.set()
        self.advisor.pending.future.result(timeout=2)
        self.planner.started.clear()

    def feedback(self, observation):
        return self.advisor.recovery(observation, self.views)

    def test_initial_and_recovery_run_in_background_and_deliver_once(self):
        self.start()
        approach = packet("reached")
        self.assertIsNone(self.feedback(approach))
        self.complete()
        self.assertEqual(self.feedback(approach), "Suggestion 1")
        self.assertIsNone(self.feedback(approach))

        stalled = packet("reached", "stalled")
        self.assertIsNone(self.feedback(stalled))
        self.assertTrue(self.planner.started.wait(2))
        self.assertIsNone(self.feedback(stalled))
        self.assertFalse(self.advisor.pending.future.done())
        self.complete()
        self.assertEqual(self.feedback(stalled), "Suggestion 2")
        self.assertIsNone(self.feedback(stalled))
        self.assertIsNone(self.advisor.pending)
        self.assertEqual(len(self.planner.calls), 2)
        self.assertEqual(self.advisor.timing(20.)["combined_policy_s"], 20.)
        self.advisor.close()
        timing = self.advisor.timing(20.)
        self.assertEqual(timing["combined_policy_s"], 20.)
        self.assertEqual(timing["delivered"], 2)
        self.assertEqual(timing["recovery_attempts"], 1)

    def test_first_stall_supersedes_a_slow_initial_plan(self):
        self.planner.wait_for_initial_cancel = True
        self.start()
        stalled = packet("stalled")
        self.assertIsNone(self.feedback(stalled))
        self.complete()
        self.assertTrue(self.planner.cancelled)
        self.assertEqual(json.loads(self.planner.calls[1][0])["phase"], "recovery")
        self.assertEqual(self.feedback(stalled), "Suggestion 2")

    def test_disconnected_planner_does_not_deliver_partial_reply(self):
        self.planner.fail = True
        self.start()
        self.complete()
        self.assertIsNone(self.feedback(packet()))
        self.assertIsNone(self.advisor.pending)
        self.planner.fail = False
        self.assertIsNone(self.feedback(packet("stalled")))
        self.complete()
        self.assertEqual(self.feedback(packet("stalled")), "Suggestion 2")

    def test_feedback_uses_a_snapshot_of_current_views_and_state(self):
        self.start()
        self.complete()
        self.feedback(packet())
        observation = packet("stalled")
        self.feedback(observation)
        observation["state"]["step"] = 99
        self.views[0][:] = b"new frame"
        self.complete()
        message, images = self.planner.calls[1]
        self.assertEqual(json.loads(message)["state"]["step"], 1)
        self.assertEqual(tuple(images), (b"fixed", b"wrist"))

    def test_gripper_action_invalidates_initial_advice(self):
        self.start()
        self.complete()
        grip = packet("commanded")
        grip["transitions"][0]["action"] = "gripper"
        self.assertIsNone(self.feedback(grip))
        self.assertIsNone(self.advisor.pending)

    def test_missing_transition_history_invalidates_initial_advice(self):
        self.start()
        self.complete()
        # A sixth move hides the first action from the five-action history.
        self.assertIsNone(self.feedback(packet(*(["reached"] * 6))))
        self.assertIsNone(self.advisor.pending)

    def test_recovered_motion_discards_advice_and_rechecks_are_bounded(self):
        self.start()
        self.complete()
        self.feedback(packet())
        history = []
        for _ in range(2):
            history.append("stalled")
            self.assertIsNone(self.feedback(packet(*history)))
            self.complete()
            history.append("reached")
            self.assertIsNone(self.feedback(packet(*history)))
            self.assertIsNone(self.advisor.pending)
        self.assertIsNone(self.feedback(packet(*history, "stalled")))
        self.assertIsNone(self.advisor.pending)
        self.assertEqual(len(self.planner.calls), 3)

    def test_terminal_feedback_discards_ready_advice_without_rechecking(self):
        self.start()
        self.complete()
        self.assertIsNone(self.feedback(packet("stalled", terminated=True)))
        self.assertIsNone(self.advisor.pending)
        self.assertEqual(len(self.planner.calls), 1)

    def test_close_cancels_the_worker_before_closing_the_planner(self):
        self.planner.wait_for_initial_cancel = True
        self.start()
        self.advisor.close()
        self.assertTrue(self.planner.cancelled)
        self.assertTrue(self.planner.closed)
        self.assertFalse(self.planner.busy_at_close)


if __name__ == "__main__":
    unittest.main()
