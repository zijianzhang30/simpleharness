import unittest
from types import SimpleNamespace
from unittest.mock import patch
from pathlib import Path

import numpy as np

from tools.planar_loop import request_text, run_policy, execute_cell, CellDeadline


class Stub:
    def __init__(self, outcomes):
        self._globals = {"robo": SimpleNamespace(state=lambda: SimpleNamespace(
            terminated=False, truncated=False, step=5))}
        self.outcomes = iter(outcomes)
        self.steps = 80

    def remaining(self):
        return self.steps

    def execute_tool(self, name, args):
        assert name == "python" and self._globals["aligned"] is False
        self.steps -= 10
        ok, result = next(self.outcomes)
        self._globals["aligned"] = ok
        return SimpleNamespace(result=result)


class LoopTests(unittest.TestCase):
    def run_case(self, outcomes):
        with patch("tools.planar_loop.generate", return_value=("code", {})) as gen:
            r = run_policy(None, Stub(outcomes), Path("trial"), seconds=360,
                           model="mock", codex_bin=None, codex_home=None)
        self.assertLessEqual(gen.call_count, 2)
        return r, gen

    def test_no_planner_roundtrip_after_alignment(self):
        r, gen = self.run_case([(np.bool_(True), {})])
        self.assertEqual(gen.call_count, 1)
        self.assertTrue(r["attempts"][0]["aligned"])
        self.assertEqual(r["steps"], 10)
        self.assertEqual(gen.call_args.args[3], Path("trial/initial.png"))

    def test_failure_uses_current_state_and_remaining_budget(self):
        for first in [(True, {"exception": "err"}), (False, {}), ("True", {})]:
            r, gen = self.run_case([first, (False, {})])
            self.assertEqual(gen.call_count, 2)
            self.assertIn("70 control steps", gen.call_args.args[2])
            self.assertEqual(gen.call_args.args[3], Path("trial/wrist.png/05.png"))
            self.assertEqual(r["steps"], 20)
            self.assertFalse(any(t["aligned"] for t in r["attempts"]))

    def test_stops_at_terminal_feedback(self):
        _, gen = self.run_case([(False, {"episode_finished": "done"})])
        self.assertEqual(gen.call_count, 1)

    def test_timeout_and_prompt(self):
        with self.assertRaises(CellDeadline):
            execute_cell(Stub([]), "code", 0)
        text = request_text(80, 360)
        for t in ("Direct control.", "Interactive control.", "np.linalg", "call finish"):
            self.assertNotIn(t, text)
        self.assertIn("aligned", text)
        self.assertIn("80 control steps", text)
