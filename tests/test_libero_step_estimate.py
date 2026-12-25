"""Compare nominal route costs with native LIBERO flight previews."""
import unittest
import numpy as np

from simpleharness.adapters.libero import policy
from simpleharness.feedback.progress import GRIP_LIMIT
from test_aligned import fixed_script
from test_libero_execution_review import make_controller


class StepEstimate(unittest.TestCase):
    def test_matches_translation_and_rotation_preview(self):
        host,ctrl = make_controller(native_preview=True)
        for pose in ([.15,0,0],[.10,0,.04,.6,1.,.2]):
            est = ctrl.dispatch('estimate_steps',[[pose],.7,2])
            preview = ctrl.dispatch('preview',['arm',pose,None,'pose',.7,[]])
            self.assertEqual(est['move_steps'],[preview['planned_steps']])
            self.assertEqual(est['gripper_reserve'],2*GRIP_LIMIT)
            self.assertEqual(est['remaining_after_reserve'],150-2*GRIP_LIMIT-est['planned_steps'])
        self.assertFalse(host.driver.log)
        self.assertFalse(ctrl.paired.history)

    def test_per_leg_limits_and_speeds(self):
        _,ctrl = make_controller()
        def estimate(points,speeds=1.,grip=0):
            return ctrl.dispatch('estimate_steps',[points,speeds,grip])
        p1,p2 = [.2,0,0],[.4,0,0]
        costs=estimate([p1,p2],[1.,.5])
        self.assertLess(*costs['move_steps'])
        self.assertEqual(estimate([p1,p2])['move_steps'],[estimate([p1])['planned_steps']]*2)
        self.assertEqual(estimate([p1,[-.2,0,0]])['status'],'split_planar_move')
        self.assertEqual(estimate([p1],.1)['status'],'over_command_budget')
        self.assertEqual(estimate([p1],grip=7)['status'],'over_budget')
        for args in (([],),([p1],[]),([p1],True),([p1],.05),([p1],1,-1),([p1],1,True),
                     ([[0,0,np.nan]],),([[0,0,0,0,0]],)):
            with self.assertRaises(ValueError):
                estimate(*args)
        self.assertEqual(ctrl.step,0)

    def test_compare_clear_routes_in_one_cell_then_execute_selected_route(self):
        host,_=make_controller(native_preview=True)
        def reply(packet,images,deadline):
            if packet['turn']==1:
                self.assertTrue(packet['capabilities']['step_estimate'])
                return """p=[.2,0,0]
a=robo.estimate_steps([[.1,0,0],p],gripper_calls=2)
b=robo.estimate_steps([p],gripper_calls=2)
assert a['planned_steps']>b['planned_steps'] and b['remaining_after_reserve']>0
assert not memory and robo.state()['step']==0
assert robo.move(pose=p,preview=True).ok
print(robo.move(pose=p).ok)"""
            self.assertEqual(packet['output'],'True\n')
            self.assertEqual(len(packet['measured_actions']),1)
            self.assertEqual(len(packet['transitions']),1)
            return 'FINISH'
        result=policy.run(host,'clear path',reply,lambda row:None,control_budget=150,
                          turns=2,seconds=30,camera_source='test',spawn=fixed_script,
                          review_actions=True,contact_motion=True,precision_motion=True)
        self.assertEqual(result['step'],len(host.driver.log))
        self.assertGreater(result['step'],0)
