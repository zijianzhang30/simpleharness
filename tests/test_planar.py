from types import SimpleNamespace
import unittest

from tools.planar import CONDITIONS, Z, planar_prompt, restrict_xy


class PlanarTests(unittest.TestCase):
    def test_same_task_and_no_fitted_model_supplied(self):
        docs = [planar_prompt(k, 12, 360).removesuffix(rule + "\n") for k, rule in CONDITIONS.items()]
        self.assertEqual(docs[0], docs[1])
        self.assertIn("80 control steps", docs[0])
        self.assertNotIn("high resolution", docs[0])
        self.assertNotIn("0.012 m", docs[0])
        self.assertNotIn("linalg", docs[0])

    def test_fixed_plane_and_guards(self):
        moves = []
        api = SimpleNamespace(state=lambda: SimpleNamespace(eef_pos=[0., 0., Z + .001]),
                              move=lambda pose: moves.append(pose))
        budget = 80
        restrict_xy(api, lambda: budget)
        api.move(delta=[.01, 0, 0])
        api.move(pose=[.01, .01, Z])
        self.assertEqual(moves, [[.01, 0., Z, 0., 0.], [.01, .01, Z, 0., 0.]])
        for v in [[0, 0, .01], [float("nan"), 0, 0], [.1, .1, 0], [0, 0, 0, .2, .2]]:
            with self.assertRaises(ValueError):
                api.move(delta=v)
        with self.assertRaises(ValueError):
            api.gripper(1)
        budget = 0
        with self.assertRaises(ValueError):
            api.move(delta=[.01, 0, 0])
        self.assertEqual(len(moves), 2)
