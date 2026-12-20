from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from simpleharness.advisor import AsyncCritic
from test_advisor import packet


class Planner:
    model = "test"
    answer = "WARN The cup appears to be on the table."

    def __call__(self, snapshot, cancel, deadline):
        self.snapshot = snapshot
        yield self.answer

    def close(self):
        pass


class CriticTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.c = AsyncCritic(Planner(), Path(tmp.name), bytes)
        self.addCleanup(self.c.close)
        self.c.initial("Pick the cup", packet(), [b"initial", b"old wrist"])
        self.views = [b"fixed", b"wrist"]

    def observe(self, *commands, stopped=False):
        p = packet(*["commanded" if isinstance(g, int) else g for g in commands], terminated=stopped)
        cmd = -1
        for t, g in zip(p["transitions"], commands):
            if isinstance(g, int):
                cmd = g
                t["action"] = "gripper"
            t["gripper_command"] = cmd
        return self.c.recovery(p, self.views)

    def finish(self):
        self.c.pending.future.result(timeout=2)

    def test_same_grasp_across_move(self):
        self.assertFalse(self.c.calls)
        self.observe(1)
        self.finish()
        self.assertEqual(self.c.planner.snapshot[1], (b"initial", b"fixed", b"wrist"))
        msg = self.observe(1, "reached")
        self.assertIn("cup", msg["warning"])
        self.assertEqual(msg["observed_step"], 1)
        self.assertIsNone(self.observe(1, "reached"))
        self.assertEqual(self.c.calls[0].record["status"], "delivered")

    def test_replace_on_release_and_bound_reviews(self):
        self.observe(1)
        self.finish()
        self.assertIsNone(self.observe(1, -1))
        self.assertEqual(self.c.calls[0].record["status"], "stale")
        self.assertEqual(self.c.calls[1].record["phase"], "release")
        self.observe(1, -1, 1)
        self.observe(1, -1, 1, -1)
        self.assertEqual(len(self.c.calls), 3)

    def test_repeated_stall_clear_and_end(self):
        self.c.planner.answer = "OK"
        self.observe("stalled", "stalled")
        self.finish()
        self.assertIsNone(self.observe("stalled", "stalled"))
        self.assertEqual(self.c.calls[0].record["status"], "clear")
        self.observe("stalled", "stalled", 1)
        self.assertIsNone(self.observe("stalled", "stalled", 1, stopped=True))
        self.assertEqual(self.c.calls[1].record["status"], "ended")
