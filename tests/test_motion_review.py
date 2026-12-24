import unittest
from types import SimpleNamespace as Obj

from simpleharness.motion_review import MotionReview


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
