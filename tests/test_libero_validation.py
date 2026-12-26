"""Synthetic scoring and asset tests for the multi-suite validation runner."""
from collections import Counter
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from experiments.libero_validation import roster, score, manifest, LIMITS


class LiberoValidation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = roster()

    def row(self, key, won=True):
        case = self.cases[key]
        return dict(benchmark='libero-pro',backend='simpleharness-aligned',
            motion='panda-native',harness_version='shared-v1',skill=False,depth=True,
            camera_source='checked_fit',capabilities={'compartments':True,'precision_motion':True},
            **{k+'_sha256':'a'*64 for k in ('core','adapter','guide','worker','layout','precision')},
            suite=case.suite,seed=case.seed,task=case.index,step_limit=LIMITS[case.base],step=110,
            replies=40,turns=9,budget_s=7200,success=won,status='completed',
            reason='native_end' if won else 'finish',model='gpt-6-astra',
            service_tier='priority',initial_detail=True)

    def test_complete_protocol(self):
        self.assertEqual(Counter(c.base for c in self.cases.values()),
                         {'spatial':380,'goal':400,'object':400,'10':380})
        self.assertEqual(Counter(c.seed for c in self.cases.values()),dict.fromkeys(range(10,20),156))
        self.assertEqual(len({c.task for c in self.cases.values()}),156)
        for key in ('libero_spatial_task_t3_s10','libero_spatial_task_t7_s10',
                    'libero_10_object_t4_s12','libero_10_task_t2_s18'):
            self.assertNotIn(key,self.cases)

    def test_strict_win_only_for_complete_run(self):
        for n,wins,expected in [(156,156,None),(1559,1559,None),(1560,1222,False),(1560,1223,True)]:
            result=score((k,self.row(k,i<wins)) for i,k in enumerate(list(self.cases)[:n]))
            self.assertEqual((result['passed'],result['finished']),(wins,n))
            self.assertIs(result['exceeds_baseline'],expected)

    def test_reject_duplicate_attempt_including_loss_then_win(self):
        k=next(iter(self.cases))
        with self.assertRaises(ValueError):
            score([(k,self.row(k,False)),(k,self.row(k))])

    def test_reject_incorrect_settings_even_if_consistent(self):
        key=next(iter(self.cases))
        for change in (dict(depth=False),dict(initial_detail=False),dict(camera_source='oracle'),
                       dict(model='other'),dict(service_tier=None),dict(precision_sha256='bad'),
                       dict(reason='reply_limit',turns=39),dict(turns=True),dict(task=False)):
            with self.subTest(change=change),self.assertRaises(ValueError):
                score([(key,dict(self.row(key,False),**change))])

    def test_manifest_uses_bddl_text_and_excludes_missing_variants(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            tasks = {}
            for c in self.cases.values():
                if c.seed != 10:
                    continue
                names = tasks.setdefault(c.suite, [f'asset_{i}' for i in range(10)])
                for folder, ext, body in [
                    ('bddl_files','.bddl','(problem LIBERO_Floor_Manipulation) (:language place a cup)'),
                    ('init_files','.pruned_init','states'),
                ]:
                    p = root/folder/c.suite/(names[c.index]+ext)
                    p.parent.mkdir(parents=True,exist_ok=True)
                    p.write_text(body)
            generated = manifest(root,tasks)
            self.assertEqual(generated.keys(),self.cases.keys())
            for key, entry in generated.items():
                self.assertEqual(entry['instruction'],'place a cup')
                self.assertEqual(entry['camera_key'],'floor')
                self.assertEqual(entry['init_index'],self.cases[key].seed)
            p.write_bytes(b'')
            with self.assertRaises(ValueError):
                manifest(root,tasks)

    def test_different_horizons_share_policy_but_not_budgets(self):
        k1,k2=list(self.cases)[:2]
        a,b=self.row(k1),self.row(k2)
        self.assertNotEqual(a['step_limit'],b['step_limit'])
        self.assertEqual(score([(k1,a),(k2,b)])['passed'],2)
        for change in (dict(step_limit=220),dict(skill=True),dict(seed=20),
                       dict(service_tier=None),dict(guide_sha256='b'*64),dict(task=8),
                       dict(model='another'),dict(reason='finish'),dict(initial_detail=False),
                       dict(step=281),dict(status='interrupted')):
            with self.subTest(change=change),self.assertRaises(ValueError):
                score([(k1,a),(k2,dict(b,**change))])
