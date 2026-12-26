"""Verify the LIBERO Cell-to-planner image path without a model or simulator."""
import unittest
import numpy as np

from simpleharness.adapters.libero import policy
from test_aligned import fixed_script
from test_contact_motion import fixture
from test_libero_execution_review import make_controller


class SavedViews(unittest.TestCase):
    def test_initial_detail_preserves_measurement_grid_and_is_sent_once(self):
        from unittest.mock import Mock
        robot = Mock()
        robot.image.return_value = np.zeros((36,48,3),np.uint8)
        original = dict(agentview=np.zeros((9,12,3),np.uint8), wrist=np.zeros((9,12,3),np.uint8))
        packet = dict(turn=1,state=dict(step=0))
        info,images = policy.initial_detail(packet,original,robot)
        self.assertEqual(info['image_order'],['agentview','wrist','initial_detail'])
        self.assertIs(images['agentview'],original['agentview'])
        self.assertNotIn('initial_detail',original)
        self.assertNotIn('image_order',packet)
        _,again = policy.initial_detail(dict(turn=2),original,robot)
        self.assertIs(again,original)
        robot.image.assert_called_once_with('agentview',resolution='high',step=0)
        with self.assertRaises(ValueError):
            policy.initial_detail(dict(turn=1,state=dict(step=1)),original,robot)
        robot.image.return_value = original['wrist']
        with self.assertRaises(ValueError):
            policy.initial_detail(packet,original,robot)

    def test_robo_look_keeps_following_queries_in_the_same_cell(self):
        host, _ = make_controller()
        def reply(packet, images, deadline):
            if packet['turn'] == 1:
                self.assertIn("p['xyz']", packet['api'])
                return """assert robo.look is look
f=robo.observe('agentview')
robo.look(f.id,crop=(1,2,5,7),zoom=3)
robo.look('wrist',crop=(1,2,5,7))
assert robo.locate('agentview',(2,3))['xyz'] is not None
print(robo.estimate_steps([[.03,0,0]],gripper_calls=2)['status'])"""
            self.assertEqual(packet['output'], 'estimate\n')
            self.assertEqual(list(images), ['agentview','wrist','look_0','look_1'])
            self.assertEqual([v['camera'] for v in packet['look_views']], ['agentview','wrist'])
            self.assertEqual(images['look_0'].shape, (12,15,3))
            self.assertEqual(packet['transitions'], [])
            return 'FINISH'
        result = policy.run(host,'inspect',reply,lambda x:None,control_budget=150,
                            turns=2,seconds=30,camera_source='test',spawn=fixed_script,
                            review_actions=True,contact_motion=True,precision_motion=True)
        self.assertEqual(result['step'],0)

    def test_worker_returns_saved_crops_in_order_exactly_once(self):
        kit, _ = make_controller()
        # Distinct cameras and robot times make a stale/current mixup visible.
        kit.robo.image = lambda camera,step,**kw: np.full(
            (9,12,3), step + (70 if camera=='agentview' else 20), np.uint8)
        audit = []
        def reply(packet, images, deadline):
            turn = packet['turn']
            if turn==1:
                self.assertTrue(packet['capabilities']['look'])
                self.assertEqual(packet['frame_ids'],dict(agentview=1,wrist=0))
                return """f=robo.observe('agentview')
assert f.id==1 and f.camera=='agentview' and f.rgb[0,0,0]==70
print(robo.move(pose=[.03,0,0]).ok)"""
            if turn==2:
                self.assertEqual(packet['output'],'True\n')
                self.assertNotEqual(packet['frame_ids']['agentview'],1)
                return """look([f.id,robo.observe('wrist').id],crop=(1,2,5,7),zoom=3)
look(1,crop=(0,0,6,6),marks=[(1,2)])
print(len(memory))"""
            if turn==3:
                self.assertEqual(packet['output'],'1\n')
                self.assertEqual(packet['image_order'],list(images))
                self.assertEqual(list(images),['agentview','wrist','look_0','look_1','look_2'])
                self.assertEqual([m['frame_id'] for m in packet['look_views']],[1,2,1])
                self.assertEqual(images['look_0'].shape,(12,15,3))
                self.assertTrue((images['look_0']==70).all())
                self.assertTrue((images['look_1']==images['wrist'][0,0,0]).all())
                np.testing.assert_array_equal(images['look_2'][1,2],[255,0,0])
                return "look(f.id,crop=(0,0,6,6))"
            if turn==4:
                self.assertEqual(list(images),['agentview','wrist','look_0'])
                self.assertTrue((images['look_0']==70).all())
                return "print(len(memory))"
            self.assertEqual(turn,5)
            self.assertEqual(packet['output'],'1\n')
            self.assertEqual(list(images),['agentview','wrist'])
            self.assertNotIn('look_views',packet)
            return 'FINISH'
        result=policy.run(kit,'inspect',reply,audit.append,control_budget=150,
                          turns=5,seconds=30,camera_source='test',spawn=fixed_script,
                          review_actions=True,contact_motion=True,precision_motion=True)
        moves=[r for r in audit if r.get('op')=='move']
        self.assertEqual(len(moves),1)
        self.assertEqual(result['step'],moves[0]['value']['steps_used'])
        self.assertEqual(sum(r.get('op')=='look' for r in audit),3)

    def test_invalid_batch_is_atomic_and_only_episode_frames_are_visible(self):
        ctrl=policy.Panda(fixture(),50,review_actions=True,contact_motion=True,precision_motion=True)
        ctrl.capture()
        for args in (([1,123],None,1,[]),(-1,None,1,[]),(True,None,1,[]),
                     (0,[0,0,12,14],1,[]),(0,None,9,[]),(0,None,1,[[10,5]]),
                     ([0]*9,None,1,[]),(0,[0.,0,1,1],1,[])):
            with self.subTest(args=args), self.assertRaises(ValueError):
                ctrl.dispatch('look',args)
        self.assertEqual(list(ctrl.capture()),['agentview','wrist'])
        ctrl.dispatch('look',[[1]*8,None,1,[]])
        with self.assertRaises(ValueError):
            ctrl.dispatch('look',[0,None,1,[]])
        self.assertEqual(len(ctrl.capture()),10)
        self.assertFalse(ctrl.paired.history)
        self.assertIsNone(ctrl.paired.finish.measured_at)
        self.assertEqual(ctrl.step,0)

    def test_legacy_mode_remains_unchanged(self):
        kit,ctrl=make_controller(precision_motion=False)
        with self.assertRaises(ValueError):
            ctrl.dispatch('look',[1,None,1,[]])
        self.assertNotIn("env['look']",policy.program(True,True,False))
