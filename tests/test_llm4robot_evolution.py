import io
import math
import os
from dataclasses import replace
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from experiments import llm4robot_evolution as evo
from experiments.llm4robot_skill_trials import fixed_configs, task_settings
from simpleharness.adapters.llm4robot import policy
from simpleharness.core.episode import COMMON
from simpleharness.core.skills import digest, load_skill, load_variant


def install(skill):
    # Use the worker startup hook without a simulator or a planner process.
    env = {}
    program = 'for line in sys.stdin:\n    pass\n'
    exec(skill.worker_program(program), dict(env=env, math=math, np=np,
                                            SimpleNamespace=SimpleNamespace,
                                            sys=SimpleNamespace(stdin=io.StringIO())))
    return env['skill']


def trace(seed, success, phase='dev'):
    return evo.Trace('L3-02', seed, phase, digest(str(seed)), success, ('observation',), True)


class Release(unittest.TestCase):
    def test_frozen_variants(self):
        prefixes = ('dac24acb4e947d', 'ba8c8ca43e4a23', '8b93548fb6106d',
                    '1ae6a83798c260', '5f2095dc7825b8')
        with patch.dict(os.environ, R5_STAGE='I'):
            program = policy.program()
        for task, prefix in zip(evo.TASKS, prefixes):
            with self.subTest(task=task):
                base = load_skill(task, 'executable')
                self.assertEqual(load_variant(task, 'executable'), base)
                skill = load_variant(task, 'executable', 'astra')
                self.assertTrue(skill.receipt()['markdown_sha256'].startswith(prefix))
                self.assertNotEqual(base.markdown, skill.markdown)
                prompt = skill.prompt(COMMON)
                self.assertEqual(prompt.count('## Task Skill'), 1)
                for section in skill.sections:
                    self.assertIn(section, prompt)
                for name, _, _ in skill.functions:
                    self.assertIn('skill.' + name + '(', prompt)
                compile(skill.worker_program(program), '<worker>', 'exec')
        self.assertIsNone(load_variant('L3-02', 'none'))
        with self.assertRaises(ValueError):
            load_variant('L3-02', 'none', 'astra')
        with self.assertRaises(ValueError):
            load_variant('L3-02', 'executable', '../other')
        with patch('simpleharness.core.skills.load_skill', return_value=replace(skill, helpers='')):
            with self.assertRaises(ValueError):
                load_variant(skill.task, 'executable', 'astra')

    def test_geometry_helpers(self):
        cup, pen, book, nut, stack = [install(load_variant(t, 'executable', 'astra')) for t in evo.TASKS]
        xy, radius = cup.rim_center_xy([[1, 0, 1], [0, 1, 1], [-1, 0, 1]])
        np.testing.assert_allclose(xy, [0, 0], atol=1e-12)
        self.assertAlmostEqual(radius, 1)
        xyz = [[0, 0, 0], [1, 0, 0], [2, 0, 0]]
        np.testing.assert_allclose(pen.cap_axis(xyz, [3, 0, 0]), [1, 0, 0])
        np.testing.assert_allclose(book.extraction_distances(xyz, np.array(xyz) + 1, [1, 0, 0]), 1)
        self.assertAlmostEqual(nut.signed_axial_turn([0, 0, 1], [1, 0, 0], [0, 1, 0]), 90)
        self.assertAlmostEqual(nut.axial_progress(*xyz, *xyz), 0)
        self.assertEqual(stack.shared_turn([1, 0], [0, 1], [1, 0], [0, 1]), (90, 0))
        self.assertEqual(stack.stack_offset([0, 0], [1, 1], [1, 0]), (1, 1))
        self.assertEqual(stack.footprint_margin([[0, 0]], [0, 0], [1, 0], [1, 1]), 1)

    def test_batch_variant(self):
        def legacy(task, seed):
            return seed, ' '.join(f'{k}={v}' for k, v in task_settings(task).items())
        config = fixed_configs(legacy, 'executable', 'astra')
        self.assertIn('SH_SKILL_VARIANT=astra', config('L3-02')[1])
        with self.assertRaises(ValueError):
            fixed_configs(legacy, 'procedure', 'astra')


class Evolution(unittest.TestCase):
    def setUp(self):
        self.parent = load_skill('L3-02', 'executable')
        self.rows = (trace(73004, True), trace(73005, False))

    def test_pooled_round_trip(self):
        def write(packet):
            self.assertEqual([r['success'] for r in packet['trajectories']], [True, False])
            self.assertNotIn('seed', packet['trajectories'][0])
            return dict(procedure='Hold the rod.', physical_knowledge='Measure the exposed axis.',
                        recovery='Check the grip after slipping.', catalog_helpers=['axial_residual'])
        child = evo.pooled(self.parent, self.rows, 'Remove nut', write)
        with tempfile.TemporaryDirectory() as tmp:
            evo.freeze(child, Path(tmp))
            restored = load_skill('L3-02', 'executable', Path(tmp))
            self.assertEqual(restored, child)
            with self.assertRaises(FileExistsError):
                evo.freeze(child, Path(tmp))
        np.testing.assert_allclose(install(restored).axial_residual(
            [0, 0, 0], [1, 0, 0], [1, 1, 0]), [0, 1, 0])
        with self.assertRaises(ValueError):
            evo.pooled(self.parent, self.rows, 'Remove nut',
                       lambda p: dict(write(p), catalog_helpers=['arbitrary()']))

    def test_reject_bad_evidence_before_writing(self):
        with self.assertRaises(ValueError):
            trace(73006, True)
        with self.assertRaises(ValueError):
            replace(self.rows[0], verified=False)
        for row in (self.rows[0], trace(73006, False, 'final'),
                    replace(self.rows[1], task='L3-03')):
            with self.assertRaises(ValueError):
                evo.pooled(self.parent, [self.rows[0], row], 'Remove nut', self.fail)

    def test_strategy_scope(self):
        def edit(_):
            return dict(edits=[dict(field='code', index=0, replacement='axial_progress', evidence=['R2'])])
        with self.assertRaises(ValueError):
            evo.revise(self.parent, self.rows, 'procedure', 'Remove nut', edit)
        child = evo.revise(self.parent, self.rows, 'adaptive', 'Remove nut', edit)
        self.assertEqual(child.sections, self.parent.sections)
        self.assertTrue(hasattr(install(child), 'axial_progress'))

    def test_promotion(self):
        self.assertEqual(evo.verdict(2, 1), 'keep')
        self.assertEqual(evo.verdict(2, 2), 'keep')
        self.assertEqual(evo.verdict(2, 4), 'promote')
        self.assertEqual(evo.verdict(2, 3), 'retest')
        self.assertEqual(evo.verdict(2, 3, (2, 2)), 'keep')
        self.assertEqual(evo.verdict(2, 3, (2, 3)), 'promote')

    def test_independent_branches_and_reuse(self):
        calls, inputs = [], []

        def evaluate(skill, phase, seed, repeat):
            calls.append((phase, seed, repeat, evo.identity(skill)))
            if phase == 'final':
                self.assertEqual(len(inputs), 18)
            ok = skill != self.parent and seed == 73000
            return replace(trace(seed, ok, phase), episode_sha256=digest(str(calls[-1])))

        def write(packet):
            inputs.append(packet)
            if packet['strategy'] == 'code' and 'axial_progress' in packet['catalog']:
                return dict(edits=[dict(field='code', index=0, replacement='axial_progress',
                                        evidence=['R1'])])
            return dict(edits=[])

        selected, decisions, scores = evo.independent(self.parent, 'Remove nut', write, evaluate)
        self.assertEqual(len(decisions), 18)
        self.assertEqual(len(scores), 2)
        self.assertEqual(sum(len(x) for x in scores.values()), 30)
        self.assertEqual(sum(c[0] == 'retest' for c in calls), 8)
        self.assertEqual(len(calls), len(set(calls)))
        self.assertEqual([k for k, s in selected.items() if s != self.parent], ['code'])
        self.assertEqual(decisions[9]['candidate'], decisions[10]['parent'])


if __name__ == '__main__':
    unittest.main()
