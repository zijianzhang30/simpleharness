"""No-model controller regressions, including the actual Panda tracking loop."""
from types import SimpleNamespace as NS
import unittest

import numpy as np

from simpleharness.adapters.libero import policy, precision
from simpleharness.adapters.libero.rgb import bind_rgb
from simpleharness.feedback.execution_review import FinishReview, StalledApproach
from simpleharness.feedback.progress import ProgressMonitor
from simpleharness.perception.geometry import Camera
from test_aligned import fixed_script
from test_contact_motion import fixture
from test_trajectory import Driver


def make_controller(frozen=False, precision_motion=True, native_preview=False):
    class Servo(Driver):
        pass

    monitor = ProgressMonitor(Servo, adaptive=True, trajectory=True)
    driver = Servo(frozen=frozen)
    ticks = driver.recorded_frame_count

    def state():
        return NS(step=ticks(), joint_pos=None, eef_pos=driver.xyz, eef_quat=driver.q,
                  eef_pitch=0., eef_yaw=0., gripper_opening=.023,
                  gripper_qpos=(.011,-.012), terminated=False, truncated=False)

    raw = NS(state=state, move_pose=driver.move_pose,
             image=lambda *a, **k: np.full((9,12,3), ticks(), np.uint8),
             _backend=NS(env_steps=ticks))
    host = NS(_globals={}, _cell_index=1, robo=raw)
    bind_rgb(host, gripper_monitor=NS(aperture_control=True) if native_preview else None,
             control_steps=ticks, control_budget=150, progress=monitor,
             preflight=lambda *args: 'verified', dual_rgb=True,
             depth_reader=lambda *args: np.ones((9,12)),
             camera_reader=lambda *args: Camera(np.eye(3),np.eye(4),12,9))
    host.driver = driver
    host._set_aperture = lambda goal: None
    if not native_preview:
        host._contact_preview = lambda p, speed, **opts: dict(ok=True, options=opts)
    ctrl = policy.Panda(host,150,review_actions=True,contact_motion=True,
                        precision_motion=precision_motion)
    return host, ctrl


class ExecutionReview(unittest.TestCase):
    def test_eight_mm_absolute_move_uses_native_relative_accuracy(self):
        _, baseline = make_controller(precision_motion=False)
        args = ['arm',[.008,0.,0.],None]
        self.assertEqual(baseline.dispatch('move',args)['steps_used'],0)
        _, ctrl = make_controller()
        args += ['xyz',1.,[]]
        self.assertTrue(ctrl.dispatch('preview',args)['options']['relative'])
        self.assertEqual(ctrl.step,0)
        r = ctrl.dispatch('move',args)
        self.assertTrue(r['ok'])
        self.assertGreater(r['steps_used'],0)
        self.assertEqual(r['tolerance_m'],.002)
        self.assertLessEqual(abs(ctrl.current.eef_pos[0]-.008),.002)
        self.assertEqual(ctrl.paired.history[0]['target'],(.008,0.,0.))

    def test_long_leg_rejection_is_shared_by_preview_and_execution(self):
        _, ctrl = make_controller()
        args = ['arm',[.45,0,0],None,'xyz',1.,[]]
        preview = ctrl.dispatch('preview',args)
        self.assertEqual(preview['status'],'split_planar_move')
        self.assertEqual(preview['midpoint_xyz'],[.225,0,0])
        with self.assertRaisesRegex(ValueError,'split_planar_move'):
            ctrl.dispatch('move',args)
        args[-1] = [preview['midpoint_xyz']]
        # The native move_pose checks start-to-goal even with a via point.
        self.assertEqual(ctrl.dispatch('preview',args)['scope'],'command')
        with self.assertRaisesRegex(ValueError,'separate'):
            ctrl.dispatch('move',args)
        self.assertEqual(ctrl.step,0)
        self.assertFalse(ctrl.paired.history)

    def test_native_preview_and_move_reject_long_command_even_with_short_legs(self):
        host, ctrl = make_controller(native_preview=True)
        path = [[.20,0,0],[.405,0,0]]
        self.assertEqual(host._contact_preview(path,1.)['status'],'split_planar_move')
        with self.assertRaisesRegex(ValueError,'split_planar_move'):
            ctrl.robot.move(pose=path[-1],via=path[:-1])
        self.assertFalse(host.driver.log)
        for point in path:
            args = ['arm',point,None,'xyz',1.,[]]
            self.assertTrue(ctrl.dispatch('preview',args)['ok'])
            self.assertTrue(ctrl.dispatch('move',args)['ok'])

    def test_planar_limit_checks_legs_and_endpoint_not_accumulated_length(self):
        for extra in ([],[0,0],[0,0,0]):
            route = [[.18,.08,0]+extra,[.30,0,0]+extra]
            self.assertIsNone(precision.planar_limit([0,0,0],route))
            route[-1][0] = .31
            self.assertEqual(precision.planar_limit([0,0,0],route)['scope'],'command')
            route[-1][0] = -.22
            self.assertEqual(precision.planar_limit([0,0,0],route)['waypoint'],1)

    def test_tail_reversal_blocks_forward_only_after_sustained_translation_lag(self):
        diag = NS(slow_channels=['translation'], recent_ticks=5, xyz_gain_m=-.003,
                  possible_slip=False)
        a = StalledApproach.measure([0,0,0],[.02,0,0],[.1,0,0],
                                    tail_gain_m=precision.tail_gain(diag))
        self.assertTrue(a.blocks(a.end,[.06,0,0]))
        self.assertFalse(a.blocks(a.end,[-.02,0,0]))
        diag.recent_ticks=2
        self.assertIsNone(precision.tail_gain(diag))
        diag.recent_ticks=5
        diag.slow_channels=['rotation']
        self.assertIsNone(precision.tail_gain(diag))
        self.assertIn('wrist', precision.stall_advice(diag,False))
        diag.possible_slip=True
        self.assertIn('support', precision.stall_advice(diag,True))

    def test_no_conversion_of_rotation_blend_or_long_move(self):
        state = NS(eef_pos=(0,0,0))
        for p in ([[.02,0,0,0,0]], [[.01,0,0],[.02,0,0]], [[.09,0,0]]):
            self.assertIsNone(precision.fine_delta(state,p,'pose'))
        self.assertIsNone(precision.fine_delta(state,[[.01,0,0]],'delta'))

    def test_stalled_approach_cannot_be_repeated_by_extending_target(self):
        host, ctrl = make_controller(frozen=True)
        for x in (.06,.08):
            result = ctrl.dispatch('move',['arm',[x,0,0],None,'xyz',1.,[]])
            self.assertEqual(result['status'],'stalled')
            host._cell_index += 1
            ctrl.capture()
            ctrl.enrich({},None)
        step = ctrl.step
        self.assertTrue(ctrl.recovery['repeat_blocked'])
        args = ['arm',[.13,.002,0],None,'xyz',1.,[]]
        self.assertEqual(ctrl.dispatch('preview',args)['status'],'repeated_stall')
        with self.assertRaisesRegex(ValueError,'Repeated stall'):
            ctrl.dispatch('move',args)
        self.assertTrue(ctrl.dispatch('preview',['arm',[-.02,0,0],None])['ok'])
        self.assertTrue(ctrl.dispatch('preview',['arm',[0,0,.04],None])['ok'])
        self.assertEqual(ctrl.step,step)
        self.assertEqual(len(ctrl.paired.history),2)

    def test_progress_and_off_axis_corrections_are_not_a_jam(self):
        a = StalledApproach.measure([0,0,0],[.02,0,0],[.1,0,0])
        b = StalledApproach.measure([.02,0,0],[.04,0,0],[.1,0,0],a)
        self.assertFalse(b.blocks([.04,0,0],[.12,0,0]))
        c = StalledApproach.measure([.04,0,0],[.04,0,0],[.04,0,.04],b)
        self.assertEqual(c.repeats,1)

    def test_stall_guard_also_checks_poses_with_unchanged_attitude(self):
        host,ctrl = make_controller(frozen=True)
        for x in (.06,.08):
            ctrl.dispatch('move',['arm',[x,0,0],None,'xyz',1.,[]])
            host._cell_index += 1
            ctrl.capture()
            ctrl.enrich({},None)
        step = ctrl.step
        for pose in ([.13,0,0,0,0], [.13,0,0,0,0,0]):
            args=['arm',pose,None,'pose',1.,[]]
            self.assertEqual(ctrl.dispatch('preview',args)['status'],'repeated_stall')
            with self.assertRaisesRegex(ValueError,'Repeated stall'):
                ctrl.dispatch('move',args)
        turn=['arm',[0,0,0,0,0,.4],None,'delta',1.,[]]
        self.assertTrue(ctrl.dispatch('preview',turn)['ok'])
        self.assertEqual(ctrl.step,step)

    def test_single_depth_pixel_does_not_end_a_relation_check(self):
        review = FinishReview()
        for step in (5,12):
            self.assertEqual(review.request(step,8,60),'compare')
            review.sample(step-1,'head',[2,3])
            review.sample(step,'head',[1,1])
            review.sample(step,'head',[1,1])
            self.assertIsNone(review.measured_at)
            if step == 5:
                self.assertEqual(review.request(step,7,60),'inspect')
                self.assertIsNone(review.request(step,6,60))
            review.sample(step,'head',[4,9])
            self.assertEqual(review.measured_at,step)

    def test_only_confirmed_identical_open_at_same_step_can_be_reused(self):
        host,ctrl = make_controller()
        from dataclasses import replace
        state = replace(ctrl.current, gripper_opening=.078)
        ctrl.current = state
        ctrl.robot.state = lambda: state
        calls = []
        def aperture(goal):
            calls.append(goal)
            host.driver._step_env(np.zeros(7))
            return NS(action='gripper',status='commanded',ok=True,steps=1,
                      settled=True,holding=False,error_m=None,opening_m=.078,
                      actual_delta=None,tolerance_m=None,control_steps_left=150-ctrl.step,
                      target=(goal,), relative=False)
        ctrl.aperture=aperture
        def command(g):
            return ctrl.dispatch('gripper',['arm',g])
        self.assertTrue(command(1)['settled'])
        again=command(1.)
        self.assertEqual((again['status'],again['steps_used']),('already_open',0))
        self.assertEqual(len(ctrl.paired.history),1)
        host.driver._step_env(np.zeros(7))
        self.assertEqual(command(1)['steps_used'],1)
        command(.5)
        command(.5)
        self.assertEqual(calls,[1,1,.5,.5])

    def test_depth_crop_and_failed_measurement(self):
        ctrl = policy.Panda(fixture(),60,review_actions=True,contact_motion=True,
                            precision_motion=True)
        r = ctrl.dispatch('measure',['wrist',[0,0,2,2],None])
        self.assertEqual(r['status'],'insufficient_evidence')
        self.assertIsNone(ctrl.paired.finish.measured_at)
        r = ctrl.dispatch('measure',['agentview',[0,0,3,3],[.95,1.05]])
        self.assertEqual(r['count'],9)
        self.assertEqual(r['center_xyz'],(1.,1.,1.))
        self.assertEqual(ctrl.paired.finish.measured_at,0)
        with self.assertRaises(ValueError):
            ctrl.dispatch('measure',['wrist',[0,0,12,12],None])
        self.assertEqual(ctrl.step,0)
        self.assertFalse(ctrl.paired.history)

    def test_opening_image_is_pre_command_and_measurement_avoids_extra_turn(self):
        host, _ = make_controller()
        def aperture(goal):
            api=host._globals['robo']
            return api.gripper(-1)
        host._set_aperture=aperture
        ticks=host.robo._backend.env_steps
        gap=[.023]
        raw_state=host.robo.state
        def state():
            s=raw_state()
            s.gripper_opening=gap[0]
            return s
        host.robo.state=state
        def open_hand(**kwargs):
            host.driver._step_env(np.zeros(7))
            gap[0]=.078
        host.robo.set_gripper=open_hand
        def reply(packet, images, deadline):
            if packet['turn']==1:
                return "print(robo.move(pose=[.03,0,0]))"
            if packet['turn']==2:
                return "print(robo.gripper('arm',1))"
            if packet['turn']==4:
                self.assertEqual(packet['finish_review'],'compare')
                self.assertIn('initial_fixed',images)
                self.assertTrue((images['before_open_fixed']==ticks()-1).all())
                self.assertTrue((images['agentview']==ticks()).all())
                self.assertEqual(packet['image_order'],list(images))
                return "print(robo.measure('agentview',(0,0,3,3)))"
            if packet['turn']==5:
                self.assertIn('measured',packet['output'])
            return 'FINISH'
        result=policy.run(host,'inspect',reply,lambda x:None,control_budget=150,
                          turns=8,seconds=30,camera_source='test',spawn=fixed_script,
                          review_actions=True,contact_motion=True,precision_motion=True)
        self.assertEqual(result['turns'],5)
        self.assertEqual(result['step'],ticks())

    def test_inspection_reuses_two_recent_wrist_views_only_after_compare(self):
        kit, ctrl = make_controller()
        kit.robo.image = lambda camera,step,**kw: np.full(
            (9,12,3), step + (70 if camera=='agentview' else 20), np.uint8)
        ctrl.capture()
        for index in range(3):
            before = NS(gap_m=.08, position=(0,0,0))
            grip = NS(gap_m=.03, squeezing=True, position=(0,0,0))
            lift = NS(gap_m=.03, squeezing=True, position=(0,0,.05))
            close = NS(action='gripper',steps=1,status='commanded',holding=True)
            ctrl.paired.after_action(close,ctrl.step,before,grip,None)
            kit.driver._step_env(np.zeros(7))
            kit.driver._step_env(np.zeros(7))
            ref=ctrl.robot.observe('wrist')
            move=NS(action='move',steps=1,status='reached',holding=True,after=ref.id)
            ctrl.paired.after_action(move,ctrl.step-1,grip,lift,[[0,0,.05]])
        kit.driver._step_env(np.zeros(7))
        ctrl.frames.clear()
        ctrl.current=ctrl.robot.state()
        ctrl.paired.review_request='inspect'
        frames=ctrl.capture()
        self.assertEqual(list(frames),['agentview','wrist','lift_wrist_4','lift_wrist_6'])
        self.assertEqual(frames['lift_wrist_4'][0,0,0],24)
        self.assertEqual(frames['lift_wrist_6'][0,0,0],26)
        self.assertEqual(frames['wrist'][0,0,0],27)
        ctrl.enrich({},None)
        self.assertEqual(list(ctrl.capture()),['agentview','wrist'])

    def test_each_lift_and_first_release_survive_a_later_full_open(self):
        def read(frame, camera):
            self.assertEqual(camera, 'agentview')
            return NS(rgb=np.full((2,2,3),frame,np.uint8))
        paired = precision.PairedFeedback(NS(read=read))
        def action(step, kind, gap, new_gap, z, holding):
            receipt = NS(action=kind, before=step, after=step+1, steps=1,
                         holding=holding, status='commanded' if kind=='gripper' else 'reached')
            paired.after_action(receipt, step, NS(gap_m=gap),
                NS(gap_m=new_gap, squeezing=new_gap<.05, position=(0,0,z)), None)
        for i in (0,10,20):
            action(i,'gripper',.08,.04,.1,True)
            action(i+1,'move',.04,.04,.11,True)
            self.assertFalse(paired.check_lift)
            action(i+2,'move',.04,.04,.15,True)
            packet = {}
            paired.enrich(packet)
            self.assertIn('lift_check',packet)
            action(i+3,'move',.04,.04,.18,True)
            self.assertFalse(paired.check_lift)
            action(i+4,'gripper',.04,.055,.18,None)
            action(i+5,'gripper',.055,.08,.22,False)
        refs = paired.finish.references(26)
        self.assertEqual(set(refs),{'before_open_fixed','lift_fixed_13','lift_fixed_23'})
        self.assertTrue((refs['before_open_fixed']==24).all())
        self.assertTrue((refs['lift_fixed_13']==13).all())
        action(26,'gripper',.08,.04,.1,True)
        action(27,'move',.04,.002,.16,False)
        self.assertFalse(paired.check_lift)
        self.assertEqual(set(paired.finish.references(28)),set(refs))

    def test_inside_xy_does_not_imply_vertical_clearance(self):
        ctrl = policy.Panda(fixture(),60,review_actions=True,contact_motion=True,
                            precision_motion=True)
        ctrl.layouts[0] = dict(step=0, axes_uv=[[1,0],[0,1]], openings=[
            dict(center_xy_m=[1,1],span_uv_m=[.2,.2],wall_z_m=[.95,1.,1.1,.97])])
        check = ctrl.dispatch('check_region',[0,0,'agentview',[1,1]])
        self.assertEqual(check['status'],'inside_xy')
        self.assertEqual(check['above_walls_m'],[.05,0.,-.1,.03])
        ctrl.robot.pixel_to_3d = lambda *args: None
        self.assertNotIn('above_walls_m',ctrl.dispatch('check_region',[0,0,'agentview',[1,1]]))

    def test_review_frames_are_isolated_and_retry_is_bounded(self):
        review=FinishReview()
        image=np.zeros((2,2,3),np.uint8)
        review.observe(0,image)
        image.fill(1)
        review.opening(9,image)
        image.fill(2)
        frames=review.references(10)
        self.assertFalse(frames['initial_fixed'].any())
        self.assertTrue((frames['before_open_fixed']==1).all())
        self.assertEqual(review.request(10,7,60),'compare')
        self.assertEqual(review.request(10,6,60),'inspect')
        self.assertIsNone(review.request(10,5,60))
        self.assertEqual(review.request(20,4,25),'compare')
        self.assertIsNone(review.request(20,3,25))
        self.assertIsNone(review.request(21,1,25))
        self.assertFalse(FinishReview().references(10))
