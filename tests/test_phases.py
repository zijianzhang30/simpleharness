import unittest
from types import SimpleNamespace as NS
from simpleharness.phases import PhaseQueue, normalize, LIMIT

MOVE=['delta',[.01,0,0]]
class PhaseTests(unittest.TestCase):
    def setUp(self):
        self.seq=[]
        self.state=NS(step=0,terminated=False,truncated=False,eef_pos=(0,0,1))
        self.feedback={}
        def send(**kw):
            self.seq.append(kw)
            self.state.step+=1
            return NS(**dict(dict(ok=True,terminated=False,truncated=False,status='reached',
                                   holding=True,control_steps_left=100),**self.feedback))
        self.q=PhaseQueue(lambda:self.state,send,lambda cmd:send(grip=cmd))
        self.v=self.q.start()

    def test_valid_input_frozen(self):
        xyz=[0,0,1.]
        self.q.offer(self.v,0,['pose',xyz,.6])
        xyz[0]=.3
        self.q.step(self.v)
        self.assertEqual(self.seq,[dict(pose=(0.,0.,1.),speed=.6)])
        self.assertIsNone(self.q.step(self.v))
        self.assertTrue(self.q.offer(self.v,1,['close']))
        self.q.step(self.v)
        self.assertEqual(self.seq[-1],dict(grip=1))

    def test_invalid_suffix(self):
        for cmd in [['open',0],['close',.5],['delta',[0,float('nan'),0]],['pose',[True,1,2]],
                    ['delta',[0,0]],['pose',[0,0,0],2],['code','do()']]:
            v=self.q.start()
            self.q.offer(v,0,MOVE)
            with self.assertRaises(ValueError):
                self.q.offer(v,1,cmd)
            self.assertIsNone(self.q.step(v))
        self.assertEqual(self.seq,[])

    def test_stop(self):
        for update in [dict(ok=False,status='stalled'),dict(terminated=True),dict(truncated=True),
                       dict(control_steps_left=0),dict(holding=False),dict(holding=None)]:
            self.feedback=update
            v=self.q.start(carrying=True)
            self.q.offer(v,0,MOVE)
            self.q.offer(v,1,['open'])
            self.q.step(v)
            self.assertIsNone(self.q.step(v))
            self.assertFalse(self.q.offer(v,2,MOVE))
        self.assertEqual(len(self.seq),6)

    def test_no_advance_after_empty_grasp(self):
        self.feedback['holding']=False
        self.q.offer(self.v,0,['close'])
        self.q.offer(self.v,1,MOVE)
        self.q.step(self.v)
        self.assertIsNone(self.q.step(self.v))
        self.assertEqual(self.seq,[{'grip':1}])

    def test_order_and_budget(self):
        for n in (0, LIMIT):
            v=self.q.start()
            for i in range(n):
                self.q.offer(v,i,MOVE)
            with self.assertRaises(ValueError):
                self.q.offer(v,n or 1,MOVE)
            self.assertIsNone(self.q.step(v))

    def test_new_version_and_stale_state(self):
        self.q.offer(self.v,0,MOVE)
        v=self.q.start()
        self.q.cancel(self.v)
        self.assertFalse(self.q.offer(self.v,1,MOVE))
        self.assertTrue(self.q.offer(v,0,MOVE))
        self.assertIsNone(self.q.step(self.v))
        self.state.step+=1
        self.assertIsNone(self.q.step(v))
        self.assertEqual(self.q.reason,'stale_or_done')
        self.assertEqual(self.seq,[])

    def test_cancel_during_commit(self):
        self.q.offer(self.v,0,['close'])
        real=self.q.gripper
        def during(cmd):
            self.assertTrue(self.q.offer(self.v,1,MOVE))
            self.q.cancel(self.v)
            with self.assertRaises(RuntimeError):
                self.q.start()
            return real(cmd)
        self.q.gripper=during
        self.q.step(self.v)
        self.assertIsNone(self.q.step(self.v))
        self.assertEqual(self.seq,[{'grip':1}])

    def test_travel(self):
        self.q.offer(self.v,0,['delta',[.20,.24,0]])
        self.assertIsNone(self.q.step(self.v))
        self.assertEqual(self.q.reason,'planar_limit')
        self.assertEqual(self.seq,[])
