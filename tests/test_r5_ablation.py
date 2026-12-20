import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from simpleharness import r5, r5_ablation
from simpleharness.r5_dual import Pair
from simpleharness.r5_kinematics import matrix, Reach, forward
from simpleharness.r5_links import Chain, bind_links, describe_links
from simpleharness.r5_workspace import shared, shared_summary
from simpleharness.r5_sweep import Sweep, _part, _minimum, feedback, bind_sweep
from test_r5_contact import state
from test_r5_general import public_tools


class R5AblationTests(unittest.TestCase):
    def setUp(self):
        directory = Path(r5.__file__).parent
        self.body = json.loads((directory/'r5_body.json').read_text())
        self.hand = json.loads((directory/'r5_hand.json').read_text())
        self.state = dict(state(),opening={'left':.5,'right':.4})
        self.p = Pair(self.hand,self.state)
        self.robo = SimpleNamespace(state=lambda:self.state)

    def test_nested_tools_and_same_guide(self):
        previous = set()
        for stage in 'ABCD':
            with patch.dict(os.environ,{'R5_STAGE':stage},clear=True):
                guide = [r5.policy_guide(t,False,True,False,True,False) for t in ('L3-02','L3-03')]
                self.assertEqual(guide[0],guide[1])
                for key in ['L3-02','L3-03','shaft_grasps','push_options','r5_pivot']:
                    self.assertNotIn(key,guide[0]+r5.worker_program())
                current = public_tools()
                self.assertLess(previous,current)
                if stage=='A':
                    self.assertEqual(current,{'observe','state','move','gripper','sync'})
                self.assertEqual('links' in current,stage in 'BCD')
                self.assertEqual('shared' in current,stage in 'CD')
                self.assertEqual('object_path' in current,stage=='D')
                previous = current
        for env in [dict(R5_STAGE='x'),dict(R5_STAGE='C',R5_PRECISION='1')]:
            with patch.dict(os.environ,env,clear=True),self.assertRaises(ValueError):
                r5.worker_program()

    def test_links_world_and_fk(self):
        bind_links(self.robo,self.body)
        summary = describe_links(self.body,self.state)
        rng = np.random.default_rng(330)
        for arm in ('left','right'):
            reach = Reach(self.state,arm)
            frames = self.robo.links(arm)
            self.assertEqual(len(frames),8)
            self.assertTrue(np.allclose(frames['base'][0],summary[arm]['origins_xyz'][0],atol=1e-5))
            self.assertTrue(np.allclose(frames['tcp'][0],reach.pos,atol=1e-5))
            for q in rng.uniform(-2.4,2.4,(12,6)):
                p,r = forward(q)
                x,y = self.robo.links(arm,q)['tcp']
                np.testing.assert_allclose(x,reach.base+reach.base_r@p,atol=1e-5)
                np.testing.assert_allclose(matrix(y),reach.base_r@r,atol=2e-5)
        with self.assertRaises(ValueError):
            self.robo.links('left',[np.nan]*6)

    def test_workspace_matches_separate_reach(self):
        s = shared_summary(self.state)
        pts = np.array([self.p.left[0],self.p.right[0],[10,10,10]])
        mask = shared(self.state,pts)
        self.assertEqual(mask.shape,(3,2))
        self.assertTrue(mask[0,0] and mask[1,1])
        self.assertFalse(mask[-1].any())
        for row in s['rows']:
            for a,b in row['x_intervals']:
                for x in np.arange(a,b+.001,s['x_step_m']):
                    self.assertTrue(shared(self.state,[[x,row['y'],row['z']]],s['wxyz'],s['wxyz']).all())
        with self.assertRaises(ValueError):
            shared(self.state,[[np.nan,0,1]])

    def test_collision_and_self_exclusions(self):
        def ball(x):
            return _part(np.array([[x,0.,0.,.02]]),(np.zeros(3),np.eye(3)))
        a = [ball(0.),ball(0.),ball(0.)]
        self.assertEqual(_minimum(a,a,(.05,None)),(.05,None))
        a.append(ball(.031))
        self.assertAlmostEqual(_minimum(a,a,(.05,None))[0],-.009)
        self.assertAlmostEqual(_minimum([ball(0.)],[ball(.039)],(.05,None))[0],-.001)

    def test_midpath_contact_even_if_endpoints_clear(self):
        model = Sweep(self.body,self.hand,self.state)
        def shape(i,q):
            p = np.array([q,0.,0.])
            return [_part(np.array([[0.,0.,0.,.01]]),(p,np.eye(3)))],(p,np.eye(3))
        with patch.object(model,'shape',side_effect=shape):
            result = model.measure([(-.1,.1),(0,0),(.1,-.1)],[.2,.2],rigid=True)
        self.assertFalse(result['clear'])
        self.assertEqual(result['inter_m'],-.02)
        self.assertIn('arms_close',result['warnings'])
        self.assertIn('relative_drift',result['warnings'])
        self.assertAlmostEqual(result['spacing_extra_m'],.2)

    def test_object_path_and_unreachable(self):
        bind_sweep(self.robo,self.body,self.hand)
        r = self.robo.sweep(left=([8,0,0],None))
        self.assertEqual(r['warnings'],['left_ik'])
        self.assertEqual(r['samples'],0)
        v = self.robo.object_path([0,0,1],[0,0,1],1,steps=3)
        self.assertEqual(len(v['waypoints']),3)
        for poses in v['waypoints']:
            np.testing.assert_allclose(self.p.relative(*poses)[0],self.p.relative()[0],atol=1e-8)
        with self.assertRaises(ValueError):
            self.robo.object_path([0,0,0],[0,0,1],90,steps=0)

    def test_grip_alert(self):
        self.assertIn('left_gap_shrank_verify_contact',
                      feedback(dict(ok=True,status='completed',grip=dict(left=dict(signal='gap_shrank')))))

    def test_worker_state_only_preview(self):
        with patch.dict(os.environ,dict(R5_STAGE='D'),clear=True):
            program = r5.worker_program()
        source = """p=robo.pair()
print(len(robo.links('left')))
print(robo.shared([p.left[0]])[0,0])
print(robo.object_path([0,0,1],[0,0,1],0,steps=2)['samples'])
print(robo.sweep(right=p.right)['samples'])
"""
        packet = json.dumps(dict(value=self.state),default=lambda x:x.tolist())
        out = subprocess.run([sys.executable,'-IBu','-c',program],
                             input='\n'.join([json.dumps(source)]+[packet]*5+['']),
                             capture_output=True,check=True,text=True,timeout=20)
        records = list(map(json.loads,out.stdout.splitlines()))
        self.assertEqual([x['op'] for x in records],['state']*5+['done'])
        self.assertEqual(records[-1]['output'].splitlines(),['8','True','9','5'])
