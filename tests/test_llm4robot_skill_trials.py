import os
from concurrent.futures import ThreadPoolExecutor
from unittest import TestCase
from unittest.mock import patch
from experiments.llm4robot_skill_trials import TASKS, GROUPS, fixed_configs, task_settings, validate_nut
from simpleharness.core.skills import NO_SKILL, load_skill


class TrialConfiguration(TestCase):
    def test_single_component_skills(self):
        for task in TASKS:
            with self.subTest(task=task):
                full = load_skill(task, GROUPS['E'])
                worker = 'for line in sys.stdin:\n    pass\n'
                suffix = full.prompt(NO_SKILL).split('### Python Helpers\n\n')[1]
                expected = {'F': full.sections[1], 'G': full.sections[2],
                            'H': '### Python Helpers\n\n' + suffix}
                for group, text in expected.items():
                    skill = load_skill(task, GROUPS[group])
                    actual = skill.prompt(NO_SKILL).split('## Task Skill\n\n')[1]
                    self.assertEqual(actual, text)
                    self.assertEqual(skill.worker_program(worker),
                                     full.worker_program(worker) if group == 'H' else worker)

    def test_all_groups_same_nut(self):
        for group in GROUPS:
            self.assertEqual(task_settings('L3-02'), dict(R5_SUITE='december', R5_DEV_SEED='73000',
                R5_CONTACT_PROFILE='studmax', R5_NUT_START='one_turn'))
            for task in set(TASKS)-{'L3-02'}:
                self.assertEqual(task_settings(task), dict(R5_SUITE='original16', R5_DEV_SEED='0',
                    R5_CONTACT_PROFILE='stock', R5_NUT_START='original'))

    def test_concurrent_configs(self):
        def legacy(task, seed):
            self.assertEqual(os.environ['R5_DEV_SEED'],str(seed))
            parts = [f'{k}={os.environ[k]}' for k in task_settings(task)
                     if k != 'R5_SUITE' or task != 'L3-02']
            return seed, ' '.join(parts)
        with patch.dict(os.environ, R5_NUT_START='original', R5_SUITE='original16'):
            config = fixed_configs(legacy,'physical')
            self.assertEqual(os.environ['R5_NUT_START'],'original')
            self.assertEqual(os.environ['R5_SUITE'],'original16')
            with ThreadPoolExecutor(8) as pool:
                for task, (seed, flags) in zip(TASKS*6,pool.map(config,TASKS*6)):
                    self.assertEqual(seed,73000 if task=='L3-02' else 0)
                    self.assertEqual(dict(w.split('=') for w in flags.split()),
                                     dict(task_settings(task),SH_SKILL_MODE='physical'))
            with self.assertRaises(ValueError):config('L3-02',0)

    def test_wrong_material_is_rejected(self):
        with self.assertRaises((KeyError,ValueError)):
            validate_nut({'nut_start':{},'task_id':'L3-02','modified_simulation':False},
                         {},{},{},{'seed':73000})
