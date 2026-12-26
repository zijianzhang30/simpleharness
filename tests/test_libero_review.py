"""Checks for the opt-in LIBERO controller without a simulator or model."""
import unittest
from types import SimpleNamespace as NS

from simpleharness.adapters.libero import policy
from simpleharness.adapters.libero.rgb import bind_rgb
from simpleharness.feedback.progress import GripperMonitor
from test_aligned import fixed_script
from test_rgb import Host


def fixture():
    kit = Host()
    bind_rgb(kit, dual_rgb=True, control_steps=kit.robo._backend.env_steps)
    kit._set_aperture = lambda opening: kit._globals['robo'].gripper(1 if opening == 0 else -1)
    return kit


class LiberoReview(unittest.TestCase):
    def test_quantized_control_uses_bounded_signed_ticks(self):
        class Driver:
            _recording = True
            _last_obs_gripper = .080
            ticks = 0

            def recorded_frame_count(self):
                return self.ticks

            def set_gripper(self, *, gripper, steps):
                self.ticks += steps
                self._last_obs_gripper -= .008 * gripper
                return {}

        monitor = GripperMonitor(Driver, aperture_control=True)
        driver = Driver()
        _, samples = monitor.drive(driver, 0, 20)
        self.assertEqual(monitor.pulses, [1]*5+[0]*3)
        self.assertAlmostEqual(samples[-1], .040)
        _, samples = monitor.drive(driver, -1, 2)
        self.assertEqual(monitor.pulses, [-1, -1])
        self.assertFalse(monitor.settled(-1, samples))
        _, samples = monitor.drive(driver, -1, 20)
        self.assertEqual(monitor.pulses, [-1]*3+[0]*3)
        self.assertAlmostEqual(samples[-1], .080)
        self.assertEqual(driver.ticks, 16)

    def test_close_without_motion_is_not_evidence_of_contact(self):
        kit = fixture()
        def failed(goal):
            kit.robo.ticks += 3
            return NS(ok=False, status='commanded', error_m=None, opening_m=.077)
        kit._set_aperture = failed
        kit.robo.opening = .077
        ctrl = policy.Panda(kit, 30, review_actions=True)
        result = ctrl.dispatch('gripper', ['arm', 0])
        self.assertEqual(result['gap_delta_m'], 0)
        self.assertEqual(result['stopped'], 'grip_unconfirmed')
        self.assertEqual(ctrl.state()['grip']['arm'], 'unknown')
        with self.assertRaisesRegex(ValueError, 'paused'):
            ctrl.dispatch('move', ['arm', [0,0,1], None])

    def test_repeated_stall_requires_changed_target(self):
        kit = fixture()
        ctrl = policy.Panda(kit, 30, review_actions=True)
        def stall(pose):
            kit.robo.ticks += 3
            return NS(ok=False, status='stalled', error_m=.02)
        ctrl.robot.move = stall
        for _ in range(2):
            ctrl.dispatch('move', ['arm', [.04,0,1], None])
            ctrl.enrich({}, None)
        with self.assertRaisesRegex(ValueError, 'Repeated stall'):
            ctrl.dispatch('move', ['arm', [.041,0,1], None])
        self.assertEqual(ctrl.step, 6)
        ctrl.dispatch('move', ['arm', [.04,0,1.05], None])
        self.assertEqual(ctrl.step, 9)

    def test_empty_fist_forced_apart_during_push_is_not_a_grasp(self):
        kit = fixture()
        def command(goal):
            kit.robo.ticks += 3
            kit.robo.opening = .0022 if goal == 0 else .078
            return NS(ok=goal == 1, status='commanded', error_m=None, opening_m=kit.robo.opening)
        kit._set_aperture = command
        ctrl = policy.Panda(kit, 30, review_actions=True)
        result = ctrl.dispatch('gripper', ['arm', 0])
        self.assertEqual(result['grip']['arm'], 'empty_or_lost')
        ctrl.enrich({}, None)
        kit.robo.opening = .0057
        result = ctrl.dispatch('move', ['arm', [.02, 0, 1], None])
        self.assertEqual(result['grip']['arm'], 'unknown')
        self.assertEqual(ctrl.state()['grip']['arm'], 'unknown')
        self.assertEqual(ctrl.dispatch('gripper', ['arm', 1])['grip']['arm'], 'not_squeezing')

    def test_finish_review_spends_one_reply_without_motion(self):
        for turns in (1, 4):
            packets, audit = [], []
            def reply(packet, images, deadline):
                packets.append(packet)
                self.assertEqual(list(images), ['agentview', 'wrist'])
                return 'FINISH'
            row = policy.run(fixture(), 'inspect', reply, audit.append, control_budget=30,
                             turns=turns, seconds=30, camera_source='test', spawn=fixed_script,
                             review_actions=True)
            self.assertEqual(row['turns'], min(turns, 2))
            self.assertEqual(row['step'], 0)
            self.assertEqual('visual_check' in packets[-1], turns > 1)
            self.assertIn('stops automatically on success', packets[0]['api'])
            if turns > 1:
                self.assertIn('FINISH concedes', packets[-1]['visual_check'])
                self.assertNotIn('Otherwise return FINISH', packets[-1]['visual_check'])
            self.assertEqual(row['reason'], 'finish')
