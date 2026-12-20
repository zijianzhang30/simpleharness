import copy
import json
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from simpleharness import r5
from simpleharness.r5_constraint import bind_constraint, hint
from simpleharness.r5_kinematics import Reach, matrix
from test_r5_general import public_tools


class ConstraintTests(unittest.TestCase):
    def setUp(self):
        # Public telemetry immediately before a high-curvature wrist motion.
        self.s = dict(decisions=11,opening=dict(left=.228,right=.144),
            joints_rad=dict(left=[-.180401,1.595352,.643537,.264998,1.0808,-.184282],
                            right=[.507463,1.901797,1.844155,-1.521206,.000302,2.078663]),
            tcp=dict(left=dict(xyz=[.20000849,1.25969116,.99649684],
                       quat_wxyz=[.15475639,.09693098,.40221029,-.89715201]),
                     right=dict(xyz=[.10452753,1.25530321,1.04976332],
                       quat_wxyz=[.00257932,-.70562477,-.00229324,.70857729])))
        self.c = dict(pivot=[.19155349,1.25450735,.98401521],axis=[.82877195,-.00442335,-.55956902])
        self.p,self.q = Reach(self.s,'left').arc(self.c['pivot'],self.c['axis'],32,.0006)
        self.native = Mock(side_effect=self.arrive)
        self.events = []
        self.robo = SimpleNamespace(state=Mock(side_effect=lambda:copy.deepcopy(self.s)),move=self.native)
        hand = json.loads(Path(r5.__file__).with_name('r5_hand.json').read_text())
        bind_constraint(self.robo,hand,self.events.append)

    def arrive(self,arm,p,q):
        self.s['tcp'][arm] = dict(xyz=p,quat_wxyz=q)
        self.s['decisions'] += 1
        return SimpleNamespace(status='completed',ok=True,reached=True,steps_used=3,message='')

    def test_plain_pass_through(self):
        self.native.side_effect = None
        for q in [None,self.q]:
            t = self.robo.move('left',self.p,q)
            self.assertIs(t,self.native.return_value)
            self.native.assert_called_with('left',self.p,q)
        self.assertEqual(self.native.call_count,2)
        self.robo.state.assert_not_called()
        self.assertEqual(self.events,[])

    def test_preview_and_dispatch(self):
        a = self.robo.review_move('left',self.p,self.q,constraint=self.c)
        self.native.assert_not_called()
        self.assertGreater(a['direct_peak_m'],.018)
        self.assertLess(a['estimated_peak_m'],.002)
        self.assertEqual(a['segments'],4)
        t = self.robo.move('left',self.p,self.q,constraint=self.c)
        self.assertTrue(t.ok)
        self.assertEqual((self.native.call_count,t.steps_used,t.constraint['completed']),(4,12,4))
        np.testing.assert_allclose(self.s['tcp']['left']['xyz'],self.p)
        np.testing.assert_allclose(matrix(self.s['tcp']['left']['quat_wxyz']),matrix(self.q))
        self.assertEqual([i['op'] for i in self.events],['review','plan','result'])

    def test_preflight_refusal(self):
        for c in [dict(self.c,tolerance=np.nan),{},dict(self.c,axis=[0,0,0]),
                  dict(self.c,pivot=[1,1,1]),dict(self.c,axis=[0,0,1])]:
            self.assertFalse(self.robo.move('left',self.p,self.q,constraint=c).ok)
        self.s['decisions'] = 58
        self.assertEqual(self.robo.move('left',self.p,self.q,constraint=self.c).constraint['reason'],
                         'decision_budget')
        self.native.assert_not_called()

    def test_stop_early(self):
        def slip(*args):
            t = self.arrive(*args)
            self.s['tcp']['left']['xyz'] += [0,.005,0]
            return t
        self.native.side_effect = slip
        t = self.robo.move('left',self.p,self.q,constraint=self.c)
        self.assertFalse(t.ok)
        self.assertEqual(t.constraint['reason'],'radial_deviation')
        self.assertEqual(self.native.call_count,1)

    def test_stop_on_guard_or_jaw(self):
        def close(*args):
            self.s['opening']['right'] = .001
            return self.arrive(*args)
        self.native.side_effect = close
        t = self.robo.move('left',self.p,self.q,constraint=self.c)
        self.assertEqual(t.constraint['reason'],'jaw_closed')
        self.assertEqual(self.native.call_count,1)
        self.native.side_effect = None
        self.native.return_value = SimpleNamespace(ok=False,status='rejected',message='',steps_used=0)
        t = self.robo.move('left',self.p,self.q,constraint=self.c)
        self.assertFalse(t.ok)
        self.assertEqual(t.constraint['completed'],0)
        self.assertEqual(self.native.call_count,2)
        self.assertEqual(self.native.return_value.status,'rejected')

    def test_isolation(self):
        self.assertTrue(hint(self.s))
        self.assertIsNone(hint(dict(opening=dict(left=1.,right=.3))))
        with patch.dict(os.environ,dict(R5_STAGE='E'),clear=True):
            original = public_tools()
        with patch.dict(os.environ,dict(R5_STAGE='F'),clear=True):
            self.assertEqual(public_tools(),original|{'review_move'})
            self.assertLess(len(r5.worker_program().encode()),131072)
            guides = [r5.policy_guide(t,False,True,False,True,False) for t in ('L3-02','L3-03')]
            self.assertEqual(guides[0],guides[1])
