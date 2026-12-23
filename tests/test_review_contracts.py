"""Offline checks for benchmark boundaries. No model client or simulator is used."""
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

from tools.aligned import campaign, libero


class Contracts(unittest.TestCase):
    def test_native_steps_match(self):
        with patch.dict(sys.modules, client=NS(planner=None)), patch.object(sys,'path',sys.path.copy()):
            from tools.robodojo.trial import validate
        job = dict(task='fixture',layout=1,seed=0,layout_sha256='f'*64)
        v = dict(layout=1,success=False,step=31,step_limit=100)
        r = dict(job,tag='a1',budget_s=5400,replies=100,skill=False,depth=False,turns=2,
                 reason='finish',score=0.,success=False,step=31,step_limit=100,verdict=v)
        validate(r,job,'a1')
        for change in [dict(step=30),dict(step_limit=120),dict(success=True),dict(skill=True)]:
            with self.assertRaises(ValueError):
                validate(dict(r,**change),job,'a1')

    def test_short_unicode_reply(self):
        with patch.dict(sys.modules, client=NS(planner=None)), patch.object(sys,'path',sys.path.copy()):
            from tools.robotwin.trial import plan
        for n,kind in [(8192,'reply'),(8193,'excess')]:
            encoder = NS(encode_ordinary=lambda text: range(n))
            def stream(*args):
                yield "print('瓶子')"
            self.assertEqual(plan(stream,dict(remaining_s=30),[],encoder)[2],kind)

    def test_capability_mismatch(self):
        caps = dict(arms=['left','right'],grip_measured=True,sync=True,depth=False,
                    feedback_resolution='native_step')
        row = dict(campaign.identity('robotwin'),backend='simpleharness-aligned',skill=False,
                   depth=False,motion='hexashell-v2',replies=40,budget_s=7200,step_limit=520,step=3,
                   camera_source='simulator',capabilities=caps)
        campaign.validate_shared('robotwin',row)
        for change in [dict(grip_measured=False),dict(depth=True),dict(sync=False)]:
            with self.assertRaises(ValueError):
                campaign.validate_shared('robotwin',dict(row,capabilities=dict(caps,**change)))

    def test_reject_start_before_toolkit_and_cleanup(self):
        play, host, stop = Mock(), Mock(), Mock()
        host.boot.return_value = ('kit','daemons')
        check = Mock(side_effect=ValueError('start differs'))
        modules = {'pyrualean.arms':NS(_to_png=None),'pyrualean.hosts.common':NS(stop_all=stop),
                   'pyrualean.libero':NS(LiberoRobot=None)}
        with patch.dict(sys.modules,modules), self.assertRaisesRegex(ValueError,'start differs'):
            libero.run_episode(play,host,None,NS(output=None,rpent_root=None),520,'checked_fit',
                               None,validate_start=check)
        check.assert_called_once_with(host.dump_card.return_value)
        play._make_backend.assert_not_called()
        stop.assert_called_once_with('kit','daemons')
