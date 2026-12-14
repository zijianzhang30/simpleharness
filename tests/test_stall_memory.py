from base64 import b64encode
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest

from simpleharness.stall_memory import HistoryReader, StallMemory
from tools.evaluate_stalls import verify_history
from tools.continue_stall import restore


class StallTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "wrist.png").mkdir()
        entries = []
        self.states = []
        for i in range(4):
            state = dict(step=i, eef_pos=[i, 0, 0], eef_quat=[1, 0, 0, 0], eef_pitch=0.,
                         eef_yaw=0., joint_pos=[0]*7, gripper_qpos=[.02, -.02], gripper_opening=.04,
                         private_evaluation="hidden")
            self.states.append(NS(**state))
            entries.append(dict(event="frame", id=i, camera="wrist", state=state))
            (self.root / "wrist.png" / f"{i:02}.png").write_bytes(bytes([i]))
            if i:
                status = "stalled" if i == 2 else "reached"
                entries.append(dict(event="transition", id=i-1, action="move", request=[i, 0, 0],
                                    relative=False, target=[i, 0, 0], actual_delta=[1, 0, 0],
                                    actual_rotation=[0, 0, 0, 1], gripper_command=1, opening_delta=0.,
                                    status=status, before=i-1, after=i, steps=10, error_m=0., cell=i,
                                    private_evaluation="hidden"))
        (self.root / "events.jsonl").write_text("".join(json.dumps(x)+"\n" for x in entries))
        self.case = StallMemory(self.root, 1)

    def test_same_current_frame_and_feedback(self):
        a, image = self.case.packet("A")
        b, pair = self.case.packet("B")
        self.assertEqual((a, image), self.case.packet("C"))
        self.assertEqual(a["last_motion"], b["last_motion"])
        self.assertEqual(image, [bytes([2])])
        self.assertEqual(pair, [bytes([2]), bytes([1])])
        self.assertEqual(a["images_in_order"][0], b["images_in_order"][0])
        self.assertNotIn("hidden", json.dumps(b))
        with self.assertRaises(ValueError):
            self.case.packet("D")

    def test_gripper_profile_is_preserved_even_before_first_grip(self):
        self.assertFalse(self.case.settle_gripper)
        path = self.root / "events.jsonl"
        events = list(map(json.loads, path.read_text().splitlines()))
        events[0]["settle_gripper"] = True
        path.write_text("".join(json.dumps(e)+"\n" for e in events))
        case = StallMemory(self.root, 1)
        self.assertTrue(case.settle_gripper)
        self.assertEqual(case.packet("A"), self.case.packet("A"))

    def test_past_only(self):
        reader = HistoryReader(self.case)
        for ages in ([], [False], [-1], [0], [3], [1, 2, 1, 2]):
            with self.assertRaises(ValueError):
                reader.read(ages)
        self.assertFalse(reader.requests)
        for _ in range(3):
            info, pair = reader.read([2, 1])
            self.assertEqual(pair, [bytes([0]), bytes([1])])
            self.assertNotIn("hidden", json.dumps(info))
        with self.assertRaises(ValueError):
            reader.read([1])
        for i in (0, 2, 3):
            with self.assertRaises(ValueError):
                StallMemory(self.root, i)

    def test_receipts_distinguish_rejections_from_delivered_frames(self):
        msg = dict(server="pyrualean", tool="read_history", status="failed", arguments={"ages": [1]},
                   result={"content": [{"type": "text", "text": "rejected"}]})
        self.assertIsNone(verify_history(self.case, msg))
        info, images = HistoryReader(self.case).read([1])
        blocks = [{"type": "text", "text": json.dumps(info)},
                  {"type": "image", "data": b64encode(images[0]).decode()}]
        msg.update(status="completed", result={"content": blocks})
        self.assertEqual(verify_history(self.case, msg), [1])
        blocks[1]["data"] = b64encode(bytes([3])).decode()
        with self.assertRaises(ValueError):
            verify_history(self.case, msg)

    def test_verified_replay_and_divergence(self):
        entries = [json.loads(x) for x in (self.root / "events.jsonl").read_text().splitlines()]
        actions = [NS(**e) for e in entries if e["event"] == "transition"]
        api = NS(move=lambda pose: actions[pose[0]-1])
        host = NS(_globals={"robo": api, "memory": NS(read=lambda frame: NS(state=self.states[frame]))},
                  robo=NS(_backend=NS(env_steps=lambda: 20)))
        self.assertEqual(restore(host, self.root, 1), (20, 1, 2))
        self.states[2].eef_pos[0] += .001
        with self.assertRaisesRegex(RuntimeError, "state mismatch"):
            restore(host, self.root, 1)


if __name__ == "__main__":
    unittest.main()
