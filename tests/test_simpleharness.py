import json
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from simpleharness import Camera, bind_h2, triangulate
from simpleharness.online import score_trace, toolkit_for
from simpleharness.replay import score


class FakeH2:
    step = 0

    def __init__(self):
        self.depth_reads = []

    def state(self):
        return SimpleNamespace(step=self.step, eef_pos=(0, 0, 0), hidden="object pose")

    def image(self, name, *, resolution, step):
        return np.full((80, 100, 3), step, dtype=np.uint8)

    def artifact(self, name, *, step):
        if name.endswith("depth.npz"):
            self.depth_reads.append(step)
            buffer = BytesIO()
            np.savez(buffer, array=np.full((80, 100), 1.0 + step))
            return buffer.getvalue()
        t = np.eye(4)
        t[0, 3] = 0.2 * step
        return json.dumps({"width": 100, "height": 80, "intrinsic_K": [[100, 0, 50], [0, 100, 40], [0, 0, 1]],
                           "extrinsic_cam2world": t.tolist()}).encode()

    def move_pose(self, **args):
        self.step += 1
        return {"reached": True}

    def set_gripper(self, **args):
        self.step += 1
        return {"closed": True}


class SimpleHarnessTests(unittest.TestCase):
    def setUp(self):
        self.raw = FakeH2()
        self.host = SimpleNamespace(robo=self.raw, _globals={})

    def take_pair(self, *, allow_depth=False):
        memory = bind_h2(self.host, allow_depth=allow_depth)
        robot = self.host._globals["robo"]
        first = robot.observe("wrist")
        robot.move((0.2, 0, 0), gripper=-1, may_move_target=False)
        second = robot.observe("wrist")
        self.assertEqual(set(first.robot_state), {"step", "eef_pos"})
        return robot, memory, first, second

    def test_b_pair_and_revisions(self):
        robot, memory, a, b = self.take_pair()
        locate = self.host._globals["triangulate_views"]
        result = locate(a.id, (40, 50), b.id, (40, 30), target="mark")
        np.testing.assert_allclose(result.xyz, (0, 0, 1), atol=1e-10)
        self.assertEqual(memory["estimates"]["mark"]["observations"], ((a.id, (40, 50)), (b.id, (40, 30))))
        self.assertIsNone(robot.measure_depth(b.id, (40, 30)))
        self.assertEqual(self.raw.depth_reads, [])
        robot.gripper(1)
        self.assertEqual(locate(a.id, (40, 50), b.id, (40, 30)).reason, "stale_observation")

    def test_depth_uses_the_source_frame(self):
        robot, _, a, b = self.take_pair(allow_depth=True)
        self.assertEqual(robot.measure_depth(a.id, (40, 50)), 1.0)
        self.assertEqual(robot.measure_depth(b.id, (40, 30)), 2.0)
        self.assertEqual(self.raw.depth_reads, [0, 1])
        np.testing.assert_allclose(robot.pixel_to_3d(a.id, (40, 50), 1), (0, 0, 1))

    def test_scores_rejections_and_keeps_denominator(self):
        _, _, a, b = self.take_pair()
        self.assertEqual(triangulate(a.calibration, (40, 50), a.calibration, (40, 50)).reason,
                         "insufficient_parallax")
        self.assertEqual(triangulate(a.calibration, (40, 50), b.calibration, (60, 30)).reason,
                         "high_reprojection_error")
        self.assertEqual(triangulate(a.calibration, (40, 50), b.calibration, (40, 70)).reason,
                         "behind_camera")
        frames = [{"calibration": json.loads(self.raw.artifact("wrist_metadata.json", step=f.step))}
                  for f in (a, b)]
        cases = [{"id": key, "frames": frames} for key in ("good", "missing", "outside", "malformed")]
        refs = {c["id"]: {"xyz": (0, 0, 1), "pixels_rc": ((40, 50), (40, 30))} for c in cases}
        result = score(cases, {"good": ((40, 50), (40, 30)), "outside": ((80, 50), (40, 30)), "malformed": []},
                       refs, tolerance_cm=2)
        self.assertEqual(result["summary"]["within_tolerance"], 1)
        self.assertEqual(result["summary"]["needs_observation"], 3)
        self.assertEqual(result["cases"][2]["reason"], "invalid_correspondence")
        self.assertEqual(result["cases"][3]["reason"], "invalid_correspondence")

    def test_calibration_snapshots_copy_inputs(self):
        k = np.array([[100, 0, 50], [0, 100, 40], [0, 0, 1]])
        transform = np.eye(4)
        calibration = Camera(k, transform, 100, 80)
        transform[0, 3] = 1
        self.assertEqual(calibration.back_project((40, 50), 1), (0, 0, 1))

    def test_live_condition_limits_camera_and_requires_geometry_evidence(self):
        class Base:
            def __init__(self):
                self.robo = FakeH2()
                self._globals = {}
                self._cell_index = 1

        with TemporaryDirectory() as folder:
            trace = Path(folder) / "simpleharness-events.jsonl"
            fixed = toolkit_for(Base, "A", trace)()._globals
            with self.assertRaises(ValueError):
                fixed["robo"].observe("agentview")
            with self.assertRaises(ValueError):
                fixed["robo"].move((0, 0, 0), gripper=-1, may_move_target=False)
            self.assertNotIn("triangulate_views", fixed)
            active = toolkit_for(Base, "B", trace)()._globals
            robot = active["robo"]
            first = robot.observe()
            with self.assertRaises(ValueError):
                active["report_localization"](first.id, (40, 50), (0, 0, 1), method="triangulation")
            robot.move((0.2, 0, 0), gripper=-1, may_move_target=False)
            second = robot.observe()
            point = active["triangulate_views"](first.id, (40, 50), second.id, (40, 30)).xyz
            active["report_localization"](first.id, (40, 50), point, method="triangulation")
            summary = score_trace(Path(folder))
            self.assertEqual(summary["inspection_moves"], 1)
            self.assertEqual(summary["wrist_observations"], 2)
            self.assertEqual(summary["reported_localizations"], 1)


if __name__ == "__main__":
    unittest.main()
