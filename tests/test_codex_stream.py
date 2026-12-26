"""Verify the app-server stream without a network, access token, account or model."""
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic
import unittest

from simpleharness.codex_stream import CodexPlanner


SERVER = """
import sys,json,time
for line in sys.stdin:
    req=json.loads(line)
    method=req['method']
    if method=='initialized':continue
    def send(**m):print(json.dumps(m),flush=True)
    if method=='initialize':
        send(id=req['id'],result={})
    if method=='thread/start':
        assert req['params']['sandbox']=='read-only'
        tier='priority' if 'service_tier="fast"' in sys.argv else None
        send(id=req['id'],result={'model':'fake','thread':{'id':'t'},'serviceTier':tier})
    if method=='turn/start':
        body=req['params']
        tid=str(req['id'])
        assert body['input'][1]['url'].startswith('data:image/png;base64,')
        command=body['input'][0]['text'].splitlines()[-1]
        send(id=req['id'],result={'turn':{'id':tid}})
        if command=='timeout':
            time.sleep(5)
            break
        s={'threadId':'t','turnId':tid}
        if command=='stale':s['turnId']='wrong'
        if command in ('retry','fatal','wrong_retry'):
            send(method='error',params=dict(threadId='t',turnId=tid if command!='wrong_retry' else 'other',
                                             error={'message':'temporary'},willRetry=command!='fatal'))
        for part in ('[0,','["finish"]]'):
            send(method='item/agentMessage/delta',params=dict(s,itemId='a',delta=part))
        if command=='retry_after_output':
            send(method='error',params=dict(s,error={'message':'temporary'},willRetry=True))
        if command=='disconnect':break
        item=dict(type='agentMessage',id='a',text='[0,["finish"]]' if command!='bad' else 'changed')
        send(method='item/completed',params=dict(s,item=item))
        send(method='turn/completed',params=dict(threadId='t',turn={'id':tid,'status':'completed'}))
"""


class Transport(unittest.TestCase):
    def setUp(self):
        folder=TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root=Path(folder.name)
        cmd=root/'planner'
        import sys
        cmd.write_text('#!'+sys.executable+'\n'+SERVER)
        cmd.chmod(0o700)
        self.planner=CodexPlanner('guide',root/'workspace','fake',{},binary=str(cmd))
        self.addCleanup(self.planner.close)

    def call(self, text, seconds=3.):
        return list(self.planner((text,[b'png']),Event(),monotonic()+seconds))

    def test_reuse_same_ephemeral_session(self):
        self.assertEqual(self.call('one'),['[0,','["finish"]]'])
        pid=self.planner.process.pid
        self.assertEqual(self.call('two'),['[0,','["finish"]]'])
        self.assertEqual(self.planner.process.pid,pid)

    def test_fast_requires_confirmed_priority_before_model_call(self):
        p=self.planner
        self.planner=CodexPlanner(p.prompt,p.workspace,p.model,p.env,binary=p.binary,fast=True)
        self.addCleanup(self.planner.close)
        self.assertTrue(self.call('one'))
        self.assertEqual(self.planner.service_tier,'priority')
        self.planner.close()
        self.planner.config=()
        with self.assertRaisesRegex(RuntimeError,'confirm priority'):
            self.call('two')

    def test_stale_mismatched_and_disconnected(self):
        for command in ['bad','stale','disconnect']:
            with self.subTest(command=command), self.assertRaises(RuntimeError):
                self.call(command)
            self.assertIsNone(self.planner.process)

    def test_retry_notification_before_a_fresh_reply(self):
        self.assertEqual(self.call('retry'),['[0,','["finish"]]'])
        for command in ('fatal','wrong_retry','retry_after_output'):
            with self.subTest(command=command), self.assertRaises(RuntimeError):
                self.call(command)
            self.assertIsNone(self.planner.process)

    def test_read_deadline(self):
        with self.assertRaises(TimeoutError):
            self.call('timeout',.2)
        self.assertIsNone(self.planner.process)
