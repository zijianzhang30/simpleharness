"""Bimanual geometry, public worker and host admission tests."""
import json
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from simpleharness import r5
from simpleharness.r5_dual import Pair, bind_dual, prepare, residual
from simpleharness.r5_kinematics import matrix
from test_r5_contact import state
from test_r5_general import public_tools


class DualTests(unittest.TestCase):
    def setUp(self):
        self.g = json.loads((Path(r5.__file__).parent/'r5_hand.json').read_text())
        self.s = dict(state(), opening=dict(left=.4,right=.7))
        self.p = Pair(self.g,self.s)

    def test_isolated_dual_profile(self):
        with patch.dict(os.environ,{'R5_DUAL':'1'}, clear=True):
            self.assertTrue({'pair','preview','dual','sync'} <= public_tools())
            self.assertEqual(r5.worker_modules(), ['geometry','heightmap','r5_kinematics',
                                                   'r5_motion','r5_dual'])
            for task in ['L3-02','L3-03']:
                guide = r5.policy_guide(task,False,True,False,True,True)
                self.assertEqual(guide,r5.GENERAL+r5.DUAL_REFERENCE)
                self.assertNotIn(task,guide)
                self.assertNotIn(task,r5.worker_program())

    def test_arc_and_follow(self):
        p = self.p
        new = p.arc([.1,.2,.3],[0,0,2],90,shift=[1,0,0])
        x,y,z = p.left[0]
        np.testing.assert_allclose(new[0][0],[1.3-y,.1+x,z])
        for arm,target in zip(('left','right'),new):
            for (a,b),(c,d) in zip(p.coupled(arm,target),new):
                np.testing.assert_allclose(a,c,atol=1e-10)
                np.testing.assert_allclose(matrix(b),matrix(d),atol=1e-10)
        np.testing.assert_allclose(p.relative()[0],p.relative(*new)[0],atol=1e-10)
        self.assertLess(residual(new,self.s)['deg'],1e-5)
        self.assertLess(residual(new,self.s)['m'],1e-10)
        fixed = p.arc([0,0,0],[0,0,1],90,spin=False)
        np.testing.assert_allclose(p.left[1],fixed[0][1])
        self.assertGreater(residual(fixed,self.s)['m'],.1)
        self.assertAlmostEqual(residual((fixed[0],new[1]),self.s)['deg'],90)

    def test_guard(self):
        p = self.p
        args = (p.left,p.right)
        self.assertTrue(p.check(*args).passed)
        self.assertEqual(prepare(self.g,self.s,'sync',args,False)[1].reasons,['sync_unavailable'])
        self.assertTrue(prepare(self.g,self.s,'sync',args,True)[1].passed)
        self.assertIn('hand_clearance',prepare(self.g,self.s,'move',('left',*p.right),False)[1].reasons)
        self.assertIn('right_ik',prepare(self.g,self.s,'move',('right',[5,0,1],None),False)[1].reasons)
        targets,info = prepare(self.g,self.s,'move',('left',p.left[0],None),False)
        self.assertTrue(info.passed)
        json.dumps(info)
        self.assertLess(residual(targets,self.s)['m'],1e-10)
        with self.assertRaises(ValueError):
            prepare(self.g,self.s,'move',('left',[0,np.nan,0],None),True)

    def test_dispatch(self):
        robo = SimpleNamespace(state=lambda:self.s,move=lambda *args:args[0],
                               sync=lambda *args:'both')
        bind_dual(robo,self.g)
        p = robo.pair()
        self.assertTrue(robo.preview(right=p.right).passed)
        self.assertEqual(robo.dual(*[p.left,p.right]),'both')
        self.assertEqual(robo.dual(left=p.left),'left')
        self.assertEqual(robo.dual(right=p.right),'right')
        with self.assertRaises(ValueError):
            robo.dual()

    def test_host_admission_precedes_native_dispatch(self):
        from contextlib import ExitStack
        from io import BytesIO
        from tempfile import TemporaryDirectory
        from unittest.mock import Mock

        p = self.p
        public_state = json.loads(json.dumps(self.s, default=lambda x:x.tolist()))
        left,right = json.loads(json.dumps([p.left,p.right],default=lambda x:x.tolist()))
        robot = Mock()
        robot.state.return_value = SimpleNamespace(step=5,opening=self.s['opening'])
        backend = SimpleNamespace(cameras=[], instruction='test',episode_over=lambda:False)
        worker = SimpleNamespace(stdin=BytesIO(),stdout=BytesIO(),wait=lambda timeout:0)
        requests = [dict(op='done',output='ready\n'),dict(code='pass'),
                    dict(op='move',args=['left',*right]),
                    dict(op='sync',args=[left,right]),
                    dict(op='move',args=['left',left[0],None]),
                    dict(op='done',output=''),dict(code='FINISH')]
        action = dict(status='completed',ok=True,steps_used=2,message='')
        with ExitStack() as stack:
            tmp = Path(stack.enter_context(TemporaryDirectory()))
            args = SimpleNamespace(task='L3-02',output=tmp,reasoning='high',
                                   model=r5.MODEL,max_decisions=60)
            stack.enter_context(patch.dict(os.environ,dict(R5_DUAL='1',R5_OVERVIEW='mock'),clear=True))
            stack.enter_context(patch.object(r5.os,'fdopen',side_effect=lambda *args:BytesIO()))
            stack.enter_context(patch.object(r5,'worker',return_value=worker))
            stack.enter_context(patch.object(r5,'public',return_value=public_state))
            stack.enter_context(patch.object(r5,'send'))
            stack.enter_context(patch.object(r5,'receive',side_effect=requests))
            dispatch = stack.enter_context(patch.object(r5,'dispatch',side_effect=[None,action]))
            result = r5.run_policy(args,SimpleNamespace(robo=robot),backend,tmp,'',[],r5.perf_counter()+100)
            self.assertTrue(result['dual_api'])
            self.assertEqual([c.args[1] for c in dispatch.call_args_list],['camera_meta','move'])
            events = [json.loads(line) for line in (tmp/'cells.jsonl').read_text().splitlines()]
        self.assertEqual([e['precheck']['passed'] for e in events if 'precheck' in e],
                         [False,False,True])
        self.assertEqual(sum('transition' in e for e in events),1)
        first,second,last = events[-1]['observation']['transitions']
        for t in first,second:
            self.assertFalse(t['ok'])
            self.assertEqual(t['steps_used'],0)
            self.assertEqual(t['status'],'precheck_failed')
        self.assertIn('sync_unavailable',second['precheck']['reasons'])
        self.assertLess(last['pair_error']['m'],1e-9)
