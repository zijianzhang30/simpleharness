import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tools.robodojo.manifest import manifest


class PublicLayouts(unittest.TestCase):
    def test_agent_track(self):
        tasks = json.loads(Path('tools/robodojo/tasks.json').read_text())
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'Eval_Layout/RoboDojo/arx_x5/0'
            path.mkdir(parents=True)
            for dim, group in tasks.items():
                for name in group:
                    for variant in ('', '_random') if dim == 'Generalization' else ('',):
                        for i in range(10, 15 if dim == 'Generalization' else 20):
                            (path / f'{name}{variant}_{i}.json').write_text('{}')
            jobs = list(manifest(0, Path(tmp)))
        self.assertEqual(len(jobs), 340)
        self.assertEqual(len({(r['task'], r['layout']) for r in jobs}), 340)
        self.assertEqual(Counter(r['dimension'] for r in jobs),
                         {'Generalization': 120, 'Precision': 80, 'Memory': 60, 'Long-Horizon': 80})
        self.assertEqual(sum(r['task'].endswith('_random') for r in jobs), 60)
        self.assertEqual(set(Counter(r['base_task'] for r in jobs).values()), {10})
        self.assertTrue(all(r['seed'] == 0 and 10 <= r['layout'] < 20 for r in jobs))
