"""The layout experiment adds one generic instruction and changes no tools."""

import unittest

from simpleharness.cells import CELL_HINT, LAYOUT_HINT
from simpleharness.libero_rgb import prompt


class LayoutHintTests(unittest.TestCase):
    def setUp(self):
        self.opts = dict(steps=520, turns=40, seconds=7200, adaptive_motion=True,
                         dual_rgb=True, segment_cells=True, aligned_depth=True,
                         pixel_to_3d=True, six_dof=True, paired_cells=True, enable_heightmap=False)

    def test_only_layout_text_changes(self):
        for task in ("place the object", "move to the other side"):
            with self.subTest(task=task):
                baseline = prompt(task, **self.opts)
                self.assertNotIn(LAYOUT_HINT, baseline)
                self.assertEqual(baseline, prompt(task, layout_hint=False, **self.opts))
                result = prompt(task, layout_hint=True, **self.opts)
                self.assertEqual(result.count(LAYOUT_HINT), 1)
                self.assertEqual(result, baseline.replace(CELL_HINT, CELL_HINT + LAYOUT_HINT))
                self.assertNotIn("stall", LAYOUT_HINT.lower())
                self.assertNotIn("robo.", LAYOUT_HINT)

    def test_requires_calibrated_paired_cells(self):
        for option in ("paired_cells", "pixel_to_3d", "aligned_depth"):
            with self.subTest(option=option), self.assertRaisesRegex(ValueError, "layout hint"):
                prompt("place the object", layout_hint=True, **{**self.opts, option: False})
