"""Offline controller contracts. All measurements and commands are synthetic."""
import json
from pathlib import Path
from types import SimpleNamespace as NS
import tempfile
import unittest
from unittest.mock import patch

from experiments.robosuite_full_episode import method_info
from experiments.offline_ablation import PolicyView
from simpleharness.adapters.llm4robot import policy as r5
from simpleharness.adapters.llm4robot.r5_dual import bind_dual
from simpleharness.adapters.robotwin.policy import TwinSource
from simpleharness.adapters.robosuite import biforge_full as panda
from simpleharness.core.episode import GUIDE, COMMON
from simpleharness.manipulation.aligned import Controller
from test_aligned import Source, Stub
from test_aligned_robosuite import Motion, World
import test_shared_harness as shared


def act(ctrl, grips=None, wait=0, preview=False):
    return ctrl.dispatch('act', [None, grips, False, preview, wait])


class MeasuredControl(unittest.TestCase):
    def test_twin_preview_and_execution_require_the_same_support(self):
        src = Source(.001)
        ctrl = Controller(src, 'robotwin', Stub())
        for preview in (True, False):
            with self.assertRaisesRegex(ValueError, 'right support empty'):
                ctrl.dispatch('release', ['left', True, preview])
            with self.assertRaisesRegex(ValueError, 'left support empty'):
                ctrl.dispatch('carry', [[0,0,.9],None,True,preview])
        self.assertEqual(src.step, 0)
        self.assertFalse(ctrl.feedback.lost)
        self.assertFalse(ctrl.feedback.reference)

    def test_no_implicit_execution_for_invalid_preview_or_opening(self):
        src = Source()
        ctrl = Controller(src, 'robotwin', Stub())
        for flag in (None, 0, 'false'):
            with self.assertRaisesRegex(ValueError, 'preview'):
                act(ctrl, {'right':1}, preview=flag)
        for value in (-1, 1.1, float('nan'), True, '0'):
            with self.assertRaisesRegex(ValueError, '0 closed, 1 open'):
                act(ctrl, {'left':value})
        self.assertEqual(src.step, 0)

    def test_twin_nonfinite_gap_is_not_an_empty_pinch(self):
        data = {arm: dict(gripper=float('nan'),grip_command=0.,joints=[0.]*6)
                for arm in ('left','right')}
        source = TwinSource(NS(proprio=lambda:data, status=lambda:{'horizon':32}), None)
        with self.assertRaisesRegex(ValueError, 'Invalid measured opening'):
            source.proprio()

    def test_subthreshold_loss_accumulates_until_physical_regrasp(self):
        source = Source(.04, limit=90)
        ctrl = Controller(source, 'robotwin', Stub())
        for gap in (.035, .030, .025):
            source.hook = lambda:source.gaps.update(right=gap)
            result = act(ctrl, wait=1)
        self.assertEqual(result['stopped'], 'right_gap_decreased')
        with self.assertRaisesRegex(ValueError, 'Grip loss'):
            act(ctrl, {'left':1}, preview=True)
        self.assertEqual(source.step,3)
        source.hook = lambda:source.gaps.update(right=.07 if source.commands['right']>.5 else .024)
        act(ctrl, {'right':1})
        act(ctrl, {'right':0})
        self.assertFalse(ctrl.feedback.lost)
        self.assertAlmostEqual(ctrl.feedback.reference['right'].gap_m,.024)
        self.assertTrue(ctrl.dispatch('release',['left',False,True])['ok'])

    def test_failed_motion_with_narrowing_requires_fresh_measurement(self):
        source = Source(.03, limit=80)
        source.gaps['right'] = .0202
        ctrl = Controller(source,'robotwin',Stub())
        def miss_target():
            source.gaps['right'] = .0137
            source.joints['right'][2] = .8
        source.hook = miss_target
        result = ctrl.dispatch('act',[{'right':([.2,0,.84],None)},None,False,False,0])
        self.assertEqual(result['stopped'],'tcp_error')
        self.assertEqual(result['state']['support_recheck'],['right'])
        start = source.step
        for preview in (True,False):
            with self.assertRaisesRegex(ValueError,'unstable'):
                ctrl.dispatch('release',['left',False,preview])
            with self.assertRaisesRegex(ValueError,'unstable'):
                act(ctrl,{'left':1},preview=preview)
        self.assertEqual(source.step,start)
        self.assertFalse(ctrl.feedback.lost)
        self.assertNotIn('support_recheck', PolicyView(ctrl,'no-grip').state())
        source.hook = lambda:None
        act(ctrl,wait=3)
        self.assertNotIn('support_recheck',ctrl.state())
        self.assertTrue(ctrl.dispatch('release',['left',False,True])['ok'])

    def test_raw_open_cannot_skip_pending_squeeze(self):
        world = World()
        world.command['left'] = 0.
        world.gaps['left'] = .033
        source = panda.PandaSource(world)
        source.squeeze_settle_steps = 1
        ctrl = Controller(source,'robosuite',Motion())
        world.observe = lambda:world.gaps.update(right=.02)
        act(ctrl,{'right':0})
        start = world.step
        for preview in (True,False):
            with self.assertRaisesRegex(ValueError,'still closing'):
                act(ctrl,{'left':1},preview=preview)
        self.assertEqual(world.step,start)
        act(ctrl,wait=3)
        self.assertEqual(act(ctrl,{'left':1},preview=True)['steps_used'],0)

    def test_empty_hand_can_reopen_after_both_have_lost_contact(self):
        src = Source()
        ctrl = Controller(src,'robotwin',Stub())
        src.hook = lambda:src.gaps.update(left=.002,right=.001)
        act(ctrl,wait=1)
        self.assertEqual(set(ctrl.feedback.lost),{'left','right'})
        self.assertTrue(act(ctrl,{'right':1},preview=True)['ok'])
        with self.assertRaises(ValueError):
            ctrl.dispatch('release',['right',False,True])

    def test_panda_crops_follow_original_rgb_once(self):
        world = World()
        with patch.object(panda, 'PandaMotion', return_value=Motion()), patch.object(panda, 'loop') as loop:
            panda.run(world,'offline',None,None,None)
        ctrl,_,_,_,_,_,guide,_,_,caps = loop.call_args.args[:10]
        self.assertTrue(caps['look'])
        self.assertFalse(caps['depth'])
        self.assertIn('0 closed, 1 open',guide)
        self.assertIn('robo.sync(',guide)
        ctrl.dispatch('look',['head',[0,0,2,3],2,[]])
        packet = {}
        frames = ctrl.append_crops(packet,ctrl.capture())
        self.assertEqual(packet['image_order'],list(frames))
        self.assertEqual(frames['look_0'].shape,(4,6,3))
        self.assertEqual(list(ctrl.append_crops({},ctrl.capture())),['head'])
        self.assertEqual(world.step,0)

    def test_ablation_hides_recheck_guidance_only(self):
        view = PolicyView(Controller(Source(),'robotwin',Stub()),'no-grip')
        prompt = (Path(__file__).resolve().parents[1]/'tools/robotwin/prompt.txt').read_text()
        _, api = view.instructions(prompt,COMMON+GUIDE)
        self.assertNotIn('support_recheck',api)
        self.assertIn('0 closed, 1 open',api)


class NativeCommands(unittest.TestCase):
    def setUp(self):
        shared.Shared.setUp(self)
        self.ctrl = r5.R5(self.robot,self.backend,60,False)

    def test_r5_release_preview_does_not_claim_missing_support(self):
        for preview in (True,False):
            with self.assertRaisesRegex(ValueError,'right support unknown'):
                self.ctrl.dispatch('release',['left',preview])
        self.assertEqual(self.robot.obs.decisions,0)
        self.ctrl.dispatch('gripper',['right',0])
        preview = self.ctrl.dispatch('release',['left',True])
        self.assertTrue(preview['ok'])
        self.assertEqual(preview['steps_used'],0)
        self.assertEqual(self.robot.obs.decisions,1)

    def test_r5_preview_respects_sync_and_rejects_stale_snapshot(self):
        robo = NS(state=self.ctrl.state)
        bind_dual(robo,self.ctrl.geometry)
        pair=robo.pair()
        report=pair.check(pair.left,pair.right)
        self.assertFalse(report.passed)
        self.assertIn('sync_unavailable',report.reasons)
        self.ctrl.dispatch('gripper',['right',0])
        with self.assertRaisesRegex(ValueError,'Refresh'):
            pair.check(pair.left,pair.right)
        self.assertEqual(self.robot.obs.decisions,1)

    def test_r5_invalid_commands_do_not_advance(self):
        for value in (-1,True,1.1,float('nan')):
            with self.assertRaisesRegex(ValueError,'0 closed, 1 open'):
                self.ctrl.dispatch('gripper',['left',value])
        with self.assertRaisesRegex(ValueError,'preview'):
            self.ctrl.dispatch('release',['left',0])
        self.assertEqual(self.robot.obs.decisions,0)

    def test_r5_cumulative_drift_uses_public_readings(self):
        for arm in ('left','right'):
            self.ctrl.dispatch('gripper',[arm,0])
        for opening in (.32,.24,.16):
            self.robot.obs.opening['left'] = opening
            result = self.ctrl.dispatch('gripper',['right',0])
        self.assertEqual(result['stopped'],'left_gap_decreased')
        with self.assertRaisesRegex(ValueError,'Grip loss'):
            self.ctrl.dispatch('release',['right',True])


class Provenance(unittest.TestCase):
    def test_receipt_describes_loaded_method(self):
        result = dict(backend='shared',harness_version='shared-v1',motion='panda',
                      capabilities={'depth':False},skill=False,depth=False,
                      core_sha256='core',adapter_sha256='adapter',guide_sha256='guide',worker_sha256='worker')
        with tempfile.TemporaryDirectory() as name:
            src=Path(name)
            self.assertIsNone(method_info(src,'biforge',True,result)['biforge_base'])
            (src/'base-manifest.json').write_text(json.dumps({'biforge_base':'source-revision'}))
            receipt = method_info(src,'biforge',True,result)
            self.assertEqual(receipt['biforge_base'],'source-revision')
            self.assertEqual(receipt['adapter_sha256'],'adapter')
            with self.assertRaisesRegex(ValueError,'sensor'):
                method_info(src,'biforge',False,result)
            self.assertNotIn('biforge_base',method_info(src,'hexashell',True,{}))

    def test_preflight_digest_binds_entry_and_refuses_stale_sources(self):
        from experiments import robosuite_full_episode as episode
        from experiments.robosuite_full_queue import dig,enable
        import os
        import sqlite3
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ,{},clear=True):
            root=Path(folder)
            task='TwoArmLift'
            src=root/'method-base'
            src.mkdir()
            (src/'controller.py').write_text('revision = 1')
            entry=Path(episode.__file__)
            expected=episode.source_digest(src,entry)
            (root/'protocol.json').write_text(json.dumps({'dual':[task]}))
            checks=root/'devchecks/one'
            checks.mkdir(parents=True)
            receipt=dict(task=task,method='biforge',check=True,step=2,source_sha256='other')
            (checks/'receipt.json').write_text(json.dumps(receipt))
            with self.assertRaisesRegex(ValueError,'preflight'):
                enable(root,'biforge','dual',[task])
            self.assertFalse((root/'queue.sqlite3').exists())
            with sqlite3.connect(root/'queue.sqlite3') as db:
                db.execute('CREATE TABLE jobs(task TEXT,method TEXT,state TEXT)')
            receipt.update(source_sha256=expected)
            (checks/'receipt.json').write_text(json.dumps(receipt))
            enable(root,'biforge','dual',[task])
            frozen=root/'releases/biforge-dual'
            self.assertEqual(expected,dig(frozen))
            self.assertEqual(expected,episode.source_digest(frozen,frozen/'entry.py'))
            (src/'controller.py').write_text('revision = 2')
            receipt.update(source_sha256=episode.source_digest(src,entry))
            (checks/'receipt.json').write_text(json.dumps(receipt))
            with self.assertRaisesRegex(ValueError,'differs'):
                enable(root,'biforge','dual',[task])
            self.assertEqual(expected,dig(frozen))


class WorkerSurface(unittest.TestCase):
    def test_tools_exported_by_actual_full_workers(self):
        import os
        import subprocess
        import sys
        from simpleharness.core.episode import program
        required = set('state observe gripper move sync pair matches dual preview carry '
                       'release look locate route turn refine_axis'.split())
        with patch.dict(os.environ, {'R5_STAGE':'I'}, clear=True):
            # The X5 and seven-joint Panda adapters ship the identical script.
            for script in (r5.program(),program()):
                cell = 'print(sorted(k for k,v in vars(robo).items() if callable(v)))'
                result = subprocess.run([sys.executable,'-IBu','-c',script],
                        input=json.dumps(cell)+'\n',text=True,capture_output=True,check=True,timeout=20)
                import ast
                tools = set(ast.literal_eval(json.loads(result.stdout)['output']))
                self.assertFalse(required-tools)

    def test_turn_alias_cannot_accidentally_execute(self):
        import test_r5_turn
        fixture = test_r5_turn.TurnTests()
        fixture.setUp()
        turn = fixture.robot.turn
        args = dict(fixture.line,deg=32,rise=.0006)
        self.assertTrue(turn('left',**args,preview=True)['passed'])
        for flags in ({'preview':None}, {'preview':True,'execute':True}):
            with self.assertRaises(ValueError):
                turn('left',**args,**flags)
        self.assertEqual(fixture.calls,[])
        self.assertTrue(turn('left',**args,preview=False)['ok'])
        self.assertTrue(fixture.calls)

    def test_matches_common_fields_and_native_options(self):
        from simpleharness.adapters.llm4robot.r5_coord import bind_coord
        from test_r5_contact import state
        from simpleharness.adapters.llm4robot.r5_dual import Pair
        geometry = json.loads((r5.r5.R5_DIR/'r5_hand.json').read_text())
        reading = dict(state(),opening=dict(left=.4,right=.8))
        pair = Pair(geometry,reading)
        robo = NS(state=lambda:reading)
        bind_coord(robo,geometry)
        options = robo.matches([pair.left],[pair.right],limit=1)
        self.assertEqual((options.options[0].i,options.options[0].j),(0,0))
        ctrl = Controller(panda.PandaSource(World()),'robosuite',Motion())
        poses = [(ctrl.arms[a]['xyz'],None) for a in ('left','right')]
        panda_options = ctrl.dispatch('matches',[[poses[0]],[poses[1]],1,False])
        for report in (options,panda_options):
            item = report['candidates'][0]
            self.assertEqual((item['i'],item['j']),(0,0))
            self.assertEqual(set(item['poses']),{'left','right'})
        self.assertEqual(ctrl.source.step,0)
