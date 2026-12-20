import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np

from simpleharness import r5
from simpleharness.r5_regrasp import bind_regrasp, refine_axis
from simpleharness.r5_kinematics import orient, matrix
from test_r5_general import public_tools


class AxisTests(unittest.TestCase):
    def test_local_fit_and_background(self):
        theta = np.linspace(-1.4, 1.4, 22)
        raw = np.array([[-d, .002-.04*d+.006*np.cos(t), .001+.006*np.sin(t)]
                        for d in np.linspace(.02, .08, 11) for t in theta])
        raw[:22, 1] += .004
        p, a = refine_axis(np.vstack([raw, [np.nan, 0, 0], [1, 1, 1]]), [0]*3, [1,0,0], .006, (.02,.08))
        np.testing.assert_allclose(p,[0,.002,.001],atol=1e-6)
        np.testing.assert_allclose(a/a[0],[1,.04,0],atol=1e-6)

    def test_flat_occluded_or_invalid(self):
        flat = np.array([[-d, y, 0] for d in np.linspace(.02,.08,11) for y in np.linspace(-.006,.006,22)])
        for data in (flat, flat[:0]):
            self.assertIsNone(refine_axis(data,[0]*3,[1,0,0],.006,(.02,.08)))
        for radius, span in [(.006,(.02,.03)),(-1,(.02,.08)),(.006,(.08,.02))]:
            with self.assertRaises(ValueError):
                refine_axis(flat,[0]*3,[1,0,0],radius,span)


class RegraspTests(unittest.TestCase):
    def setUp(self):
        self.events = []
        self.gaps = dict(left=.3, right=.21)
        self.loaded = True
        self.decisions = 10
        self.line = np.array([.1, .4, .9]), np.array([1.,0,0])
        self.robo = SimpleNamespace(
            state=lambda:dict(opening=self.gaps.copy(), decisions=self.decisions),
            orient=orient, pair=lambda:SimpleNamespace(check=lambda **kw: SimpleNamespace(passed=True)),
            turn_options=lambda *args:[dict(index=0,segments=1)],
            gripper=self.gripper, move=self.move, reach=lambda arm:self.wrist, turn=self.turn)
        bind_regrasp(self.robo)

    def gripper(self, arm, opening):
        self.events.append('close' if opening<.3 else 'open')
        self.gaps[arm] = max(opening, .28) if self.loaded else opening
        return SimpleNamespace(ok=False, status='completed')

    def move(self, arm, p, q):
        self.events.append('move')
        self.wrist = SimpleNamespace(pos=p, r=matrix(q))
        return SimpleNamespace(ok=True, status='completed')

    def turn(self, arm, p, a, deg, **kwargs):
        self.events.append('turn')
        self.assertTrue(kwargs['execute'])
        return dict(ok=True,relative_tcp_deg=deg)

    def cycle(self, **kwargs):
        args = dict(arm='left',locate=lambda:self.line,closings=[[0,1,0]],deg=95,depth=.014,
                    gap=.014,release=.034,execute=True)
        return self.robo.regrasp_turn(**(args|kwargs))

    def test_single_stroke_and_fresh_target(self):
        p, a = self.line
        shifted = p+[0,.003,0]
        seen = iter([self.line]*2+[(shifted,a)]*3)
        t = self.cycle(locate=lambda:next(seen))
        self.assertTrue(t['ok'])
        self.assertEqual(self.events,['open','move','move','close','turn'])
        self.assertEqual(t['stroke']['relative_tcp_deg'],95)
        np.testing.assert_allclose(self.wrist.pos,shifted+.014*a)

    def test_no_dispatch(self):
        self.assertTrue(self.cycle(execute=False)['passed'])
        self.assertEqual(self.cycle(locate=lambda:None)['reason'],'unseen')
        for kw in [dict(gap=.035),dict(deg=180),dict(execute='False'),dict(closings=[])]:
            with self.assertRaises(ValueError):
                self.cycle(**kw)
        self.decisions=56
        self.assertEqual(self.cycle()['reason'],'decision_budget')
        self.assertEqual(self.events,[])

    def test_slip_during_approach(self):
        p, a = self.line
        seen = iter([self.line]*3+[(p+[0,0,.006],a)])
        self.assertEqual(self.cycle(locate=lambda:next(seen))['reason'],'alignment')
        self.assertEqual(self.events,['open','move','move'])

    def test_no_load(self):
        self.loaded=False
        self.assertEqual(self.cycle()['reason'],'no_load')
        self.assertNotIn('turn',self.events)

    def test_anchor_lost(self):
        def drop(*args):
            self.gaps['right'] = 0
            return self.gripper(*args)
        self.robo.gripper=drop
        self.assertEqual(self.cycle()['reason'],'anchor_gap')
        self.assertEqual(self.events,['open'])

    def test_worker_tools(self):
        with patch.dict(os.environ,{'R5_STAGE':'H'},clear=True):
            before = public_tools()
        with patch.dict(os.environ,{'R5_STAGE':'I'},clear=True):
            self.assertEqual(public_tools(),before|{'refine_axis','regrasp_turn'})
            self.assertLess(len(r5.worker_program().encode()),131072)
            self.assertEqual(*[r5.policy_guide(k,False,True,False,True,False) for k in ('L3-02','L3-03')])
