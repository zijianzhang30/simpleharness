"""The old clients and the new package must share state, resources and policy code."""
from importlib import import_module
from pathlib import Path
import unittest

from simpleharness._compat import _ALIASES
from simpleharness._paths import ROOT, cell_source_path
from simpleharness.core import episode


class LayoutTests(unittest.TestCase):
    def test_flat_imports_share_module_state(self):
        for old, new in _ALIASES.items():
            with self.subTest(old=old):
                self.assertIs(import_module(old), import_module(new))

    def test_script_imports_use_canonical_modules(self):
        for old, new in {
            'episode': 'simpleharness.core.episode',
            'robotwin': 'simpleharness.adapters.robotwin.policy',
            'dojo.grip': 'simpleharness.adapters.robodojo.policy',
            'llm4robot': 'simpleharness.adapters.llm4robot.policy',
            'libero': 'simpleharness.adapters.libero.policy',
            'campaign': 'experiments.campaign',
            'audit': 'experiments.audit',
            'offline_ablation': 'experiments.offline_ablation',
        }.items():
            with self.subTest(module=old):
                self.assertIs(import_module('tools.aligned.'+old), import_module(new))

    def test_shared_resources(self):
        self.assertEqual(ROOT, Path(__file__).resolve().parents[1])
        for name in ('geometry','heightmap','r5_kinematics','r5_dual'):
            self.assertEqual(cell_source_path(name), Path(import_module('simpleharness.'+name).__file__))
        for name in ('../geometry','r5_../other','r5_foo/bar','advisor'):
            with self.assertRaises(ValueError):
                cell_source_path(name)
        for name in ('robotwin','robodojo','llm4robot','libero-pro'):
            self.assertEqual(len(episode.adapter_digest(name)),64)
        self.assertEqual(episode.GUIDE,(ROOT/'tools/aligned/guide.txt').read_text())
