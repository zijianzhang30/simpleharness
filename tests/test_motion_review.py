import unittest
from types import SimpleNamespace as Obj

from simpleharness.motion_review import MotionReview, recovery_hint


class MotionReviewTests(unittest.TestCase):
    def setUp(self):
        self.review = MotionReview()
        self.frames = {}
        for i in range(3):
            s = Obj(step=i, eef_pos=(.012*i, 0., 1.))
            for n, cam in enumerate(("wrist", "agentview")):
                index = 10 + 2*i + n
                self.frames[index] = Obj(id=index, state=s, camera=cam, rgb=f"rgb{index}")

    def read(self, frame, camera="wrist"):
        return self.frames[frame + int(camera == "agentview")]

    def send(self, i=0, auto=True, **changes):
        t = Obj(before=10 + 2*i, after=12 + 2*i, action='move', status='stalled',
                id=i, steps=9, error=None, truncated=False, terminated=False,
                actual_delta=(.012, 0., 0.), target=(.05+.012*i, 0., 1.), control_steps_left=20)
        vars(t).update(changes)
        fixed, wrist = self.frames[t.after+1], self.frames[t.after]
        out = [fixed.rgb, wrist.rgb] if auto else ['crop']
        return self.review.packet(t, fixed, wrist, self.read, out, auto), out

    def test_pose_and_pair_order(self):
        p, imgs = self.send()
        self.assertEqual(p['requested_xyz_mm'], [50, 0, 0])
        self.assertEqual(p['actual_xyz_mm'], [12, 0, 0])
        self.assertEqual(imgs, ['rgb13','rgb12','rgb11','rgb10'])
        self.assertEqual(self.send(1)[1], ['rgb15','rgb14'])

    def test_prior_auto_pair_and_explicit_images(self):
        self.assertIsNone(self.send(status='reached')[0])
        self.assertEqual(self.send(1)[0]['added_frames'], 0)
        self.assertEqual(self.send(auto=False)[1], ['crop'])
        self.assertEqual(self.send(1)[0]['added_frames'], 2)

    def test_no_heuristic_or_terminal_recovery(self):
        for args in [dict(steps=0), dict(terminated=True), dict(truncated=True),
                     dict(control_steps_left=0), dict(action='gripper'), dict(error='fault'),
                     dict(actual_delta=(.01,0,0)), dict(actual_delta=(float('nan'),0,0))]:
            p, imgs = self.send(**args)
            self.assertIsNone(p)
            self.assertEqual(len(imgs),2)

    def test_stale_frame(self):
        self.frames[11].state = self.frames[12].state
        self.assertIsNone(self.send()[0])


class RecoveryHintTests(unittest.TestCase):
    @staticmethod
    def move(i):
        return Obj(id=i, before=2*i, after=2*i+2, action="move", status="stalled",
                   truncated=False, terminated=False, error=None, steps=13,
                   control_steps_left=79, target=(.1, 0., 1.), actual_delta=(.02, 0., 0.),
                   diagnostic=Obj(recent_ticks=5, xyz_gain_m=-.00078), holding=None)

    def test_per_goal_sign_and_unknown_grip(self):
        a, b = self.move(0), self.move(1)
        a.target = (-.1, 0., 1.)
        a.holding = True
        result = recovery_hint([a,b], (.04, 0., 1.))
        self.assertEqual([x["hand_xyz_gain_mm"] for x in result["moves"]], [-20, 20])
        self.assertEqual(result["moves"][1]["tail_gain_mm"], -.8)
        self.assertIsNone(result["moves"][1]["holding"])
        self.assertNotIn("object_moved", result)

    def test_only_on_second_adjacent_valid_interruption(self):
        a, b, c = [self.move(i) for i in range(3)]
        end = (.04, 0., 1.)
        for seq in [[], [a], [a,c], [a,b,c]]:
            self.assertIsNone(recovery_hint(seq, end))
        a.status = "reached"
        self.assertIsNotNone(recovery_hint([a,b,c], end))
        for changes in [dict(control_steps_left=0), dict(truncated=True), dict(error="fault"),
                        dict(steps=0), dict(status="rejected"), dict(before=4),
                        dict(actual_delta=None), dict(action="gripper")]:
            other = self.move(1)
            vars(other).update(changes)
            self.assertIsNone(recovery_hint([self.move(0), other], end))
