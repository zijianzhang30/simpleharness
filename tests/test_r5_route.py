"""Zero-shot R5 preview tests. No evaluator or model."""
from types import SimpleNamespace
import unittest

import numpy as np
from simpleharness.r5_contact import Reach, matrix, rotation
from simpleharness.r5_route import bind_route, route, axial
from test_r5_board import observed


class RouteTests(unittest.TestCase):
    def setUp(self):
        self.state = observed()
        self.left = Reach(self.state, 'left')

    def test_distance_and_unreachable(self):
        arm = self.left
        pose = (arm.pos, None)
        plan = route(arm, [pose, pose])
        self.assertTrue(plan['feasible'])
        self.assertAlmostEqual(plan['travel'], 0.)
        bad = route(arm, [pose, ([4.,0.,0.],None)])
        self.assertFalse(bad['feasible'])
        self.assertEqual(bad['failed'], 1)
        self.assertIsNone(bad['travel'])
        with self.assertRaises(ValueError):
            route(arm, [])

    def test_symmetry_and_relative_motion(self):
        robo = SimpleNamespace(reach=lambda arm: Reach(self.state,arm))
        bind_route(robo)
        center = np.array([.18, 1.13, 1.04])
        a = np.array([.91,.33,.26])
        a /= np.linalg.norm(a)
        plans = robo.axial('left',center,a,[0.,1.,0.],deg=20.,rise=.001,symmetry=6)
        self.assertTrue(plans)
        for plan in plans:
            pre, touch, turn = [plan[k] for k in ('pre', 'contact', 'turn')]
            np.testing.assert_allclose(pre[0]-touch[0], .04*a)
            np.testing.assert_allclose(touch[0] + .012*matrix(touch[1])[:,0], center)
            np.testing.assert_allclose(turn[0]-touch[0], .001*a)
            np.testing.assert_allclose(matrix(turn[1]), rotation(a,np.deg2rad(20.))@matrix(touch[1]))
            checked = robo.route('left', [pre,touch,turn])
            self.assertEqual(checked['legs'], plan['legs'])
            self.assertAlmostEqual(checked['travel'], sum(plan['legs']))
            self.assertTrue(checked['feasible'])

    def test_no_commands_on_bad_input(self):
        for kw in [dict(clearance=0.),dict(recess=.019),dict(rise=np.nan),dict(symmetry=0)]:
            with self.assertRaises(ValueError):
                axial(self.left,[.2,1.1,1.05],[1.,0.,0.],[0.,0.,1.],**kw)
        self.assertEqual(axial(self.left,[4.,0.,0.],[1.,0.,0.],[0.,0.,1.]),[])
        with self.assertRaises(ValueError):
            axial(self.left,[.2,1.1,1.05],[1.,0.,0.],[1.,0.,0.])


class ProfileTests(unittest.TestCase):
    def test_shared_guide_and_no_task_hints(self):
        self.check_guide(60, 40)

    def test_extended_policy_budget(self):
        self.check_guide(120, 80)

    def check_guide(self, decisions, turns):
        from dataclasses import make_dataclass
        import io
        import os
        from pathlib import Path
        import tempfile
        from unittest.mock import MagicMock, patch
        from simpleharness import r5

        class Robot:
            def state(self):
                return make_dataclass('State', [('decisions', int)])(0)

        prompts = []
        env = dict(R5_PRECISION='1', R5_GRIP='1', R5_ZERO_SHOT='1', R5_OVERVIEW='mock')
        with patch.dict(os.environ, dict(env, R5_POLICY_TURNS=str(turns))):
            for task in ['L3-02','L3-03','L2-05']:
                with tempfile.TemporaryDirectory() as tmp:
                    args = SimpleNamespace(model=r5.MODEL, reasoning='high', max_decisions=decisions,
                                           output=Path(tmp), task=task)
                    backend = SimpleNamespace(cameras=[], episode_over=lambda:False, instruction=task)
                    with patch.object(r5,'worker',return_value=MagicMock()), \
                         patch.object(r5,'dispatch'), patch.object(r5,'pictures',return_value=({},[])), \
                         patch.object(r5.os,'fdopen',side_effect=lambda *a,**kw:io.BytesIO()), \
                         patch.object(r5,'send') as sent, patch.object(r5,'receive',side_effect=[
                             dict(op='done',output='ready\n'),dict(code='FINISH')]):
                        result = r5.run_policy(args, SimpleNamespace(robo=Robot()),backend,Path(tmp),
                                               None,None,float('inf'))
                        packet = sent.call_args.args[1]
                    self.assertTrue(result['zero_shot'] and result['grip_feedback'])
                    self.assertFalse(result['task_guidance'])
                    self.assertEqual(packet['packet']['instruction'],task)
                    self.assertEqual(packet['packet']['turns_left'], turns)
                    self.assertEqual(packet['packet']['state']['max_decisions'], decisions)
                    self.assertEqual(result['max_decisions'], decisions)
                    self.assertIn(f'Up to {turns} Cells, {decisions} motion', packet['prompt'])
                    prompts.append(packet['prompt'])
        self.assertEqual(len(set(prompts)),1)
        self.assertIn(r5.TOOL_REFERENCE,prompts[0])
        for guide in [*r5.GUIDANCE.values(), r5.PRECISION]:
            self.assertNotIn(guide,prompts[0])
