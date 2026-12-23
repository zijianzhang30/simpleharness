import json
import os
import sys
from collections import Counter
from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools.robodojo.manifest import manifest


class ReviewQueue(unittest.TestCase):
    def test_audited_interruptions_only(self):
        trial = SimpleNamespace(HASH='prompt', MODEL='model', save=None, ssh=None, validate=None)
        with patch.dict(sys.modules, trial=trial):
            process = run_path('tools/robodojo/queue_trials.py')['process']
        job = dict(task='insert_key',seed=0,layout=11,layout_sha256='digest')
        ready = {'Assets/Eval_Layout/RoboDojo/arx_x5/0/insert_key_11.json':'digest'}
        prefix = 'insert_key-0-11-a'
        audit = {}
        with TemporaryDirectory() as tmp:
            original = Path.cwd()
            os.chdir(tmp)
            try:
                self.check_attempts(process,job,ready,prefix,audit)
            finally:
                os.chdir(original)

    def check_attempts(self,process,job,ready,prefix,audit):
        for attempt in range(1,4):
            name = prefix+str(attempt)
            path = Path(name)
            path.mkdir()
            (path/'requested').touch()
            (path/'turns.jsonl').write_text('{}\n')
            self.assertEqual(process(job,ready,audit)['state'],'review')
            audit[name] = dict(layout_sha256='digest',reason='interrupted',
                               responses=1,replacement=prefix+str(attempt+1))
        row = process(job,ready,audit)
        self.assertEqual((row['state'],row['run']),('pending',prefix+'4'))
        self.assertEqual(process(job,{},audit)['state'],'assets')
        for key,value in [('replacement',prefix+'5'),('layout_sha256','wrong'),('responses',2)]:
            with patch.dict(audit[prefix+'3'],{key:value}):
                self.assertEqual(process(job,ready,audit)['state'],'review')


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
