import unittest

from tools.llm4robot.score_nut_removal import METHODS, TASKS, comparison_table, endpoints


class NutRemovalTests(unittest.TestCase):
    def test_both_flags_required_without_final_grip(self):
        for turned in (True, False):
            for detached in (True, False):
                c = dict(rotation_witness=turned, nut_detached=detached, nut_held=False)
                r = dict(task_id='L3-02', status='finished', evaluation_validity='valid',
                         task_evaluated=True, executed_actions=10, success=False,
                         assessment=dict(metrics=dict(criteria=c)))
                self.assertEqual(endpoints(r), (False, turned and detached, detached))
                with self.assertRaises(ValueError):
                    endpoints(dict(r, executed_actions=0))

    def test_only_rescore_nut_and_skip_pending(self):
        rows = [dict(method=m, task=t, run=f'{m}_{t}_{i}', state='valid',
                     success=str(t == 'L1-04'))
                for m in METHODS for t in TASKS for i in range(5)]
        scores = {r['run']: True for r in rows if r['task'] == 'L3-02'}
        next(r for r in rows if r['task'] == 'L3-02')['state'] = 'running'
        table = '\n'.join(comparison_table(rows, scores))
        self.assertIn('SimpleHarness | 5/5 | 0/5 | 0/5 | 4/4 | 0/5 | 9/24 | 37.5%', table)
        self.assertIn('ASPIRE | 5/5 | 0/5 | 0/5 | 5/5 | 0/5 | 10/25 | 40.0%', table)
        rows[-1]['run'] = rows[0]['run']
        with self.assertRaises(ValueError):
            comparison_table(rows, scores)
