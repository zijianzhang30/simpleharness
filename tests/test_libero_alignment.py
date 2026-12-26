import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np

from experiments.libero_alignment import samples


class ArchivedDepth(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        initial = b'{}'
        self.key = hashlib.sha256(initial).hexdigest()
        (self.root/'settled-state.json').write_bytes(initial)
        (self.root/'settings.json').write_text(json.dumps(
            dict(settled_sha256=self.key, camera_key='camera-A')))
        state = dict(robot0_eef_pos=[0, 0, 0], robot0_eef_quat=[0, 0, 0, 1])
        steps = [dict(step_idx=i, state=state) for i in range(10)]
        (self.root/'states.json').write_text(json.dumps(dict(steps=steps)))
        for j, name in enumerate(['agentview', 'wrist']):
            folder = self.root/(name+'_depth.npz')
            folder.mkdir()
            for i in range(1, 10):
                np.savez(folder/f'{i:02}.npz', array=np.full((2, 2), i+j))

    def test_depth_pairs_and_partition(self):
        seen, provenance = set(), {}
        pairs = list(samples([self.root], 'training', seen, provenance))
        self.assertEqual(len(pairs), 6)
        self.assertEqual(len(provenance[self.key]['depths']), 12)
        self.assertEqual(pairs[0].fixed_depth[0, 0], 1)
        self.assertEqual(pairs[-1].wrist_depth[0, 0], 10)
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            list(samples([self.root], 'checks', seen, provenance))

    def test_changed_reset(self):
        (self.root/'settled-state.json').write_text('changed')
        with self.assertRaisesRegex(ValueError, 'changed reset'):
            list(samples([self.root], 'training', set(), {}))
