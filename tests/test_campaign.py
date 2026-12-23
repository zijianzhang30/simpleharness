"""Offline checks for the shared schedulers. No SSH, models or simulators."""
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from tools.aligned import campaign, dojo_batch


class Campaign(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.runs = self.root/'runs'
        self.runs.mkdir()
        root = patch.object(campaign,'ROOT',self.root)
        root.start()
        self.addCleanup(root.stop)

    def test_planner_route_is_local_and_scoped(self):
        folder = self.runs/'robodojo-shared-test'
        route = self.root/'.config'/'simpleharness'/folder.name/'planner-proxy'
        route.parent.mkdir(parents=True)
        with patch.object(Path,'home',return_value=self.root), \
                patch.object(dojo_batch.socket,'create_connection') as connect:
            self.assertEqual(dojo_batch.planner_route(folder),{})
            route.write_text('http://outside.example:1234')
            route.chmod(0o600)
            self.assertEqual(dojo_batch.planner_route(folder),{})
            address = 'http://127.0.0.1:1234'
            route.write_text(address)
            route.chmod(0o644)
            self.assertEqual(dojo_batch.planner_route(folder),{})
            connect.assert_not_called()
            route.chmod(0o600)
            self.assertEqual(dojo_batch.planner_route(folder)['HTTPS_PROXY'],address)
            self.assertEqual(dojo_batch.planner_route(self.runs/'another'),{})
            connect.side_effect = ConnectionRefusedError()
            self.assertEqual(dojo_batch.planner_route(folder),{})

    def test_paused_client_and_version_check(self):
        for bench,previous in campaign.SOURCES.items():
            old = self.runs/previous
            old.mkdir()
            (old/'manifest.json').write_text('[]')
            (old/'hosts.local.json').write_text('[]')
            folder = self.runs/(bench+'-shared-test')
            campaign.prepare(folder.name,'client')
            self.assertTrue((folder/'pause').exists())
            campaign.campaign(folder,bench)
            with self.assertRaises(FileExistsError):
                campaign.prepare(folder.name,'client')
            (folder/'profile.json').write_text('{}')
            with self.assertRaises(ValueError):
                campaign.campaign(folder,bench)

    def test_isolated_policy(self):
        old = self.runs/campaign.SOURCES['robodojo']
        legacy = old/'bench/XPolicyLab/policy/SimpleHarness'
        legacy.mkdir(parents=True)
        (legacy/'model.py').write_text('original')
        server = old/'bench/XPolicyLab/setup_policy_server.py'
        server.write_text('original server')
        (old/'bench/eval_result').mkdir()
        (old/'ready.json').touch()
        (self.runs/'robodojo340-20261220/hexashell').mkdir(parents=True)
        model = self.root/'tools/aligned/dojo/model.py'
        deploy = self.root/'tools/robodojo/x5/deploy.py'
        for file in (model,deploy,deploy.with_suffix('.yml')):
            file.parent.mkdir(parents=True,exist_ok=True)
            file.touch()
        folder = self.runs/'robodojo-shared-test'
        campaign.prepare(folder.name,'host')
        self.assertEqual((folder/'bench/XPolicyLab/policy/SimpleHarness/model.py').resolve(),model)
        entry = folder/'bench/XPolicyLab/setup_policy_server.py'
        self.assertEqual(entry.read_bytes(),server.read_bytes())
        self.assertEqual(entry.resolve(),entry)
        entry.rename(entry.with_suffix('.bak'))
        entry.symlink_to(server)
        with self.assertRaisesRegex(ValueError,'Policy server'):
            campaign.preflight(folder.name)
        self.assertFalse((folder/'bench/eval_result').exists())
        self.assertEqual((legacy/'model.py').read_text(),'original')
        estimated = model.with_name('grip_model.py')
        estimated.touch()
        new = self.runs/'robodojo-shared-grip-test'
        campaign.prepare(new.name,'host')
        self.assertEqual((new/'bench/XPolicyLab/policy/SimpleHarness/model.py').resolve(),estimated)
        self.assertNotEqual(campaign.campaign(folder,'robodojo'),campaign.campaign(new,'robodojo'))
        (new/'profile.json').write_bytes((folder/'profile.json').read_bytes())
        with self.assertRaisesRegex(ValueError,'versions differ'):
            campaign.campaign(new,'robodojo')

    def test_dojo_queue_uses_shared_children(self):
        folder = self.runs/'robodojo-shared-test'
        folder.mkdir()
        (folder/'profile.json').write_text(json.dumps(campaign.identity('robodojo')))
        trial,queue = Mock(),Mock()
        with patch.object(Path,'cwd',return_value=folder), patch.object(sys,'argv',['dojo_batch']), \
                patch.object(sys,'path',sys.path.copy()), \
                patch.dict(sys.modules,trial=trial,queue_trials=queue):
            (folder/'pause').touch()
            with self.assertRaisesRegex(SystemExit,'paused'):
                dojo_batch.main()
            queue.main.assert_not_called()
            (folder/'pause').unlink()
            dojo_batch.main()
            queue.main.assert_called_once()
            self.assertEqual(queue.TRIAL,Path(dojo_batch.__file__).resolve())
            trial.run.assert_not_called()

    def test_twin_profiles(self):
        project = Path(__file__).resolve().parents[1]
        env = dict(os.environ,PYTHONPATH=os.pathsep.join(map(str,[project/'tools/robotwin',project])))
        env.pop('ROBOTWIN_PROFILE',None)
        code = ("import sys, types; sys.modules['client']=types.SimpleNamespace(planner=None); "
                "import trial; print(trial.PROFILE)")
        for name,profile in [('robotwin-shared-test','shared-v1'),('legacy','baseline')]:
            folder = self.runs/name
            folder.mkdir()
            args = [sys.executable,'-B','-c',code]
            self.assertEqual(subprocess.check_output(args,env=env,cwd=folder,text=True).strip(),profile)
            wrong = 'baseline' if profile=='shared-v1' else 'shared-v1'
            bad = subprocess.run(args,cwd=folder,env=dict(env,ROBOTWIN_PROFILE=wrong),
                                 text=True,capture_output=True)
            self.assertNotEqual(bad.returncode,0)
            self.assertIn('Unknown RoboTwin profile',bad.stderr)
