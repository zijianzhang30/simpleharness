"""Synthetic, paired, fixed Cells. Nothing here submits a task or calls a planner."""
import unittest

import numpy as np

from simpleharness.aligned import Controller
from test_aligned import Source, Stub, fixed_script
from tools.aligned.episode import ROOT, LIMITS, GUIDE, loop
from tools.aligned.offline_ablation import PolicyView, VARIANTS, HIDDEN

CELL = """
if hasattr(robo, 'carry'):
    robo.carry([0.,0.,.9], preview=False)
else:
    robo.dual(([-.2,0.,.9],None),([.2,0.,.9],None),linear=True)
print(hasattr(robo,'carry'), 'grip' in robo.state(), hasattr(memory[-1],'grip'),
      'gap' in memory[-1].state['left'], 'opening' in memory[-1].state['right'])
"""


class PairedViews(unittest.TestCase):
    def view(self, variant):
        source = Source()
        source.opening = dict(left=.45, right=.45)
        return PolicyView(Controller(source,'robotwin',Stub()),variant)

    def test_same_start_commands_and_memory(self):
        prompt = (ROOT/'tools/robotwin/prompt.txt').read_text()
        traces = []
        for variant in VARIANTS:
            with self.subTest(variant=variant):
                view = self.view(variant)
                visible, carry = variant != 'no-grip', variant != 'no-carry'
                caps = dict(arms=['left','right'],sync=True,depth=False,
                            grip_measured=visible,feedback_resolution='native_step')
                traces.append([])
                def trace():
                    traces[-1].append(np.concatenate([view.source.joints[a] for a in caps['arms']]
                                                      + [list(view.source.commands.values())]))
                view.source.hook = trace
                trace()
                def reply(packet, images, deadline):
                    self.assertEqual(packet['capabilities']['grip_measured'],visible)
                    self.assertEqual('grip' in packet['state'],visible)
                    self.assertEqual('opening' in packet['state']['left'],visible)
                    if packet['turn']==1:
                        effective, api = view.instructions(prompt, packet['api'])
                        self.assertEqual('measured opening' in effective,visible)
                        self.assertEqual('last_event' in api,visible)
                        self.assertEqual('grip_unsettled' in api,visible)
                        self.assertEqual('robo.carry' in api,carry)
                        self.assertEqual('right minus left XYZ' in api,carry)
                        return CELL
                    self.assertEqual(packet['output'],f'{carry} {visible} {visible} {visible} {visible}\n')
                    self.assertEqual(len(packet['transitions']),1)
                    self.assertEqual('grip' in packet['transitions'][0],visible)
                    return 'FINISH'
                row = loop(view,'robotwin','fixed lift',reply,lambda row:None,view.worker_script(),
                           GUIDE,*LIMITS['robotwin'],caps,'injected',spawn=fixed_script)
                self.assertEqual((row['reason'],row['step']),('finish',3))
                np.testing.assert_array_equal(traces[-1],traces[0])

    def test_guard_survives_each_condition(self):
        for variant in VARIANTS:
            with self.subTest(variant=variant):
                view = self.view(variant)
                view.source.hook = lambda: view.source.gaps.update(left=.012)
                result = view.dispatch('act',[None,None,False,False,3])
                self.assertFalse(result['ok'])
                if variant=='no-grip':
                    self.assertTrue(HIDDEN.isdisjoint(result))
                    self.assertTrue(HIDDEN.isdisjoint(result['state']))
                    self.assertEqual(result['stopped'],'motion_stopped')
                for op,args in [('release',['right',True,False]),
                                ('act',[None,{'right':1.},False,False,0])]:
                    with self.assertRaises(ValueError) as err:
                        view.dispatch(op,args)
                    if variant=='no-grip':
                        self.assertEqual(str(err.exception),'Motion rejected')
                self.assertEqual(view.source.step,1)

    def test_no_carry_rejects_raw_calls(self):
        view = self.view('no-carry')
        for preview in (True,False):
            with self.assertRaisesRegex(ValueError,'Unavailable'):
                view.dispatch('carry',[[0,0,.9],None,True,preview])
        self.assertEqual(view.source.step,0)


class CoordinationTrial(unittest.TestCase):
    def test_basic_only_removes_coordinated_target_helpers(self):
        from simpleharness.core.episode import run
        from simpleharness.adapters.robotwin.ablation import BasicController
        from experiments.campaign import identity, validate_shared
        for group in ('basic','full'):
            source = Source()
            def reply(packet,images,deadline):
                if packet['turn']==1:
                    self.assertEqual('right minus left XYZ' in packet['api'],group=='full')
                    for name in ('carry','matches','pair'):
                        self.assertEqual('robo.'+name+'(' in packet['api'],group=='full')
                    return """
print([hasattr(robo,n) for n in ('carry','matches','pair')])
print(robo.sync(([-.2,0,.9],None),([.2,0,.9],None),linear=True).ok)
"""
                self.assertEqual(packet['output'],str([group=='full']*3)+'\nTrue\n')
                self.assertEqual(packet['state']['grip']['left'],'possible_contact')
                return 'FINISH'
            row = run(source,'robotwin','lift',reply,lambda row:None,
                      backend=Stub(),spawn=fixed_script,condition=group)
            self.assertEqual(row['step'],3)
            row.update(coordination=group,step_limit=20,motion='hexashell-v2')
            validate_shared('robotwin',row,group=group)
            self.assertEqual(row['guide_sha256'],identity('robotwin',group=group)['guide_sha256'])
            with self.assertRaises(ValueError):
                validate_shared('robotwin',row,group='basic' if group=='full' else 'full')
        ctrl = BasicController(Source(),'robotwin',Stub())
        for op in ('carry','matches'):
            with self.assertRaisesRegex(ValueError,'Unavailable'):
                ctrl.dispatch(op,[])
        self.assertEqual(ctrl.source.step,0)

    def test_carry_independent_targets(self):
        source = Source()
        ctrl = Controller(source,'robotwin',Stub())
        args = [[0.,-.08,1.115],[.30,0.,0.],False]
        ctrl.dispatch('carry',args+[True])
        self.assertEqual(source.step,0)
        self.assertTrue(ctrl.dispatch('carry',args+[False])['ok'])
        np.testing.assert_allclose(source.joints['left'][:3],[-.15,-.08,1.115])
        np.testing.assert_allclose(source.joints['right'][:3],[.15,-.08,1.115])
