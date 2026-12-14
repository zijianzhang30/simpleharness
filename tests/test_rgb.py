from contextlib import contextmanager
from dataclasses import FrozenInstanceError
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest

import numpy as np

from simpleharness import bind_rgb
from simpleharness.libero_rgb import LOOP_HINT, disable_depth, install_recorder, prompt, toolkit_for
from simpleharness.panda import body_description


class Robot:
    def __init__(self):
        self.step = self.ticks = 0
        self.pos = [0., 0., 1.]
        self.joints = [0.] * 7
        self.quat = [0., 0., 0., 1.]
        self.yaw = 0.
        self.opening = 0.08
        self.calls = []
        self.images = []
        self.terminated = self.truncated = False
        self._backend = NS(env_steps=lambda: self.ticks)

    def state(self):
        return NS(step=self.step, eef_pos=self.pos, eef_quat=self.quat, joint_pos=self.joints,
                  eef_pitch=0., eef_yaw=self.yaw, gripper_qpos=(self.opening/2, -self.opening/2),
                  gripper_opening=self.opening, terminated=self.terminated, truncated=self.truncated,
                  object_names=["secret"], object_pose=[0, 1, 2])

    def image(self, camera, *, resolution, step):
        self.images.append((camera, resolution, step))
        return np.full((9, 12, 3), step, np.uint8)

    def artifact(self, *args, **kwargs):
        raise AssertionError("no metadata or depth permitted")

    def move_pose(self, *, xyz, target_pitch, target_yaw, gripper):
        if math.dist(self.pos[:2], xyz[:2]) > .3:
            raise ValueError("planar limit")
        self.calls.append(("move", gripper))
        self.step += 1
        self.pos[:] = xyz
        self.pos[0] -= .002
        self.ticks += 4
        if target_yaw is not None:
            self.yaw = target_yaw
            self.quat[:] = [0, 0, math.sin(self.yaw/2), math.cos(self.yaw/2)]
        return NS(steps_used=5, reached=True)

    def set_gripper(self, *, gripper):
        self.calls.append(("jaw", gripper))
        self.opening = .026 if gripper == 1 else .08
        self.ticks += 5
        self.step += 1


class Host:
    def __init__(self):
        self.robo = Robot()
        self._globals = {"robo": self.robo}
        self._cell_index = 1
        self.displayed = []
        self._display = self.displayed.append

    def get_tools_spec(self):
        return [{"name": "python", "description": "old"}, {"name": "finish"}]


class RGBTests(unittest.TestCase):
    def setUp(self):
        self.host = Host()
        self.raw = self.host.robo
        self.events = []
        self.m = bind_rgb(self.host, record=self.events.append, control_steps=self.raw._backend.env_steps)
        self.r = self.host._globals["robo"]
        self.look = self.host._globals["look"]

    def test_body_profile_is_opt_in_and_does_not_change_actions(self):
        args = dict(task="Test", steps=290, turns=40, seconds=900, adaptive_motion=True)
        base = prompt(**args)
        extra = prompt(**args, describe_body=True)
        self.assertIn(body_description(), extra)
        self.assertEqual(extra.replace(body_description(), ""), base)
        self.assertNotIn("approach_axis", base)
        self.assertFalse(hasattr(self.r.state(), "jaw_axis"))
        with TemporaryDirectory() as folder:
            path = Path(folder) / "events.jsonl"
            host = toolkit_for(Host, path, describe_body=True)()
            r = host._globals["robo"]
            self.assertEqual(set(vars(r)), set(vars(self.r)))
            host.robo.quat = [1., 0., 0., 0.]  # straight down, yaw 0
            frame = r.observe()
            self.assertEqual(frame.state.approach_axis, (0., 0., -1.))
            self.assertEqual(frame.state.jaw_axis, (0., -1., 0.))
            self.assertEqual(r.state(), frame.state)
            self.assertEqual(host.robo.ticks, 0)
            t = r.move(delta=[.03, 0, 0])
            self.assertEqual((t.steps, host.robo.calls), (4, [("move", -1)]))
            saved = host._globals["memory"].read(frame=t.before)
            self.assertEqual(saved.state, frame.state)
            with self.assertRaises(FrozenInstanceError):
                saved.state.jaw_axis = (1., 0., 0.)
            log = json.loads(path.read_text().splitlines()[0])
            self.assertEqual(log["state"]["jaw_axis"], [0., -1., 0.])
            self.assertNotIn("secret", path.read_text())

    def test_hand_axes_for_tilt_yaw_and_quaternion_sign(self):
        with TemporaryDirectory() as folder:
            host = toolkit_for(Host, Path(folder) / "events.jsonl", describe_body=True)()
            r = host._globals["robo"]
            h = math.sqrt(.5)
            cases = [((h, h, 0, 0), (0, 0, -1), (1, 0, 0)),  # down, yaw pi/2
                     ((h, 0, 0, h), (0, -1, 0), (0, 0, 1)),  # pitch -pi/2
                     ((h, 0, 0, -h), (0, 1, 0), (0, 0, -1))]
            for q, approach, jaw in cases:
                for sign in (1, -1):
                    host.robo.quat = [sign*x for x in q]
                    s = r.state()
                    np.testing.assert_allclose(s.approach_axis, approach, atol=1e-12)
                    np.testing.assert_allclose(s.jaw_axis, jaw, atol=1e-12)
                    self.assertAlmostEqual(np.dot(s.approach_axis, s.jaw_axis), 0.)

    def test_boundary_auto_capture_and_relative_motion(self):
        self.assertEqual(set(vars(self.r)), {"observe", "state", "move", "gripper"})
        self.assertEqual(set(self.host._globals), {"robo", "memory", "look"})
        self.assertFalse(hasattr(self.r.state(), "object_names"))
        self.assertFalse(self.raw.images)
        with self.assertRaises(ValueError):
            self.r.observe("agentview")
        t = self.r.move(delta=[.03, 0, 0, 0, math.pi/2])
        self.assertEqual([("wrist", "low", 0), ("wrist", "low", 1)], self.raw.images)
        self.assertEqual((0, 1, 4, True), (t.before, t.after, t.steps, t.relative))
        self.assertEqual(t.target, (.03, 0., 1., 0., math.pi/2))
        np.testing.assert_allclose(t.actual_delta, [.028, 0, 0])
        np.testing.assert_allclose(t.actual_rotation, [0, 0, math.sqrt(.5), math.sqrt(.5)])
        self.assertEqual(self.m.read().status, "reached")
        self.assertEqual(self.m.read(frame=0).state.eef_pos, (0, 0, 1))
        self.assertEqual(self.r.observe().id, 1)
        self.assertEqual(len(self.raw.images), 2)
        self.assertEqual(self.host.displayed, [])
        self.assertEqual((self.host.images, self.host.feedback), ("none", "pure"))
        self.assertFalse(hasattr(self.r.observe(), "calibration"))
        json.dumps(self.events, allow_nan=False)

    def test_feedback_loop_hint_is_prompt_only_and_opt_in(self):
        kwargs = dict(task="Open the drawer", steps=290, turns=40, seconds=900)
        base = prompt(**kwargs)
        self.assertTrue(base.endswith("40 Python calls, 900 seconds."))
        self.assertNotIn(LOOP_HINT.strip(), base)
        self.assertEqual(base, prompt(**kwargs, encourage_loop=False))
        self.assertEqual(base + "\n" + LOOP_HINT, prompt(**kwargs, encourage_loop=True))

    def test_dual_frames_are_time_aligned_and_searchable_from_either_camera(self):
        host = Host()
        old = host.robo.image
        host.robo.image = lambda camera, **kw: old(camera, **kw) + (70 if camera == "agentview" else 0)
        m = bind_rgb(host, dual_rgb=True)
        r = host._globals["robo"]
        self.assertEqual(set(vars(r)), {"observe", "state", "move", "gripper"})
        a, w = r.observe("agentview"), r.observe()
        self.assertEqual((a.state, a.time_s), (w.state, w.time_s))
        self.assertNotEqual(a.id, w.id)
        t = r.move(delta=[.05, 0, 0])
        self.assertEqual(t.before, w.id)
        g = m.read(frame=t.after, camera="agentview")
        self.assertEqual(g.id, r.observe("agentview").id)
        self.assertEqual(m.read(frame=a.id, camera="wrist").id, w.id)
        self.assertEqual(m.search(frame=a.id), (t,))
        self.assertEqual(m.search(frame=g.id), (t,))
        self.assertEqual(r.gripper(-1).before, t.after)
        self.assertEqual(len(m.search(frame=g.id)), 2)
        self.assertEqual(len(host.robo.images), 6)
        self.assertEqual(host.displayed, [])
        host._globals["look"]([a.id, t.after, g.id])
        self.assertEqual([int(x[0, 0, 0]) for x in host.displayed], [70, 1, 71])
        with self.assertRaises(ValueError):
            g.rgb.setflags(write=True)
        with self.assertRaises(ValueError):
            m.read(camera="agentview")
        with self.assertRaises(ValueError):
            m.read(frame=t.after, camera="depth")
        self.assertEqual(host.robo.ticks, 9)

    def test_missing_view_does_not_publish_half_a_pair(self):
        h, events = Host(), []
        m = bind_rgb(h, dual_rgb=True, record=events.append)
        old = h.robo.image
        h.robo.image = lambda name, **kw: old(name, **kw) if name == "wrist" else None
        with self.assertRaisesRegex(ValueError, "agentview"):
            h._globals["robo"].observe()
        self.assertFalse(events)
        with self.assertRaises(KeyError):
            m.read(frame=0)
        h.robo.image = old
        self.assertEqual(h._globals["robo"].observe().id, 0)
        self.assertEqual(h.robo.ticks, 0)

    def test_dual_and_segment_prompts_are_independent(self):
        args = dict(task="test", steps=290, turns=40, seconds=900, adaptive_motion=True)
        default = prompt(**args)
        self.assertNotIn("agentview", default)
        self.assertNotIn("t.ok", default)
        dual = prompt(**args, dual_rgb=True)
        self.assertIn('robo.observe("agentview")', dual)
        self.assertNotIn("t.ok", dual)
        self.assertIn("t.ok", prompt(**args, segment_cells=True))
        self.assertNotIn("agentview", prompt(**args, segment_cells=True))
        self.assertIn("memory.read(frame=t.after", prompt(**args, dual_rgb=True, segment_cells=True))
        with self.assertRaises(ValueError):
            prompt(**args, settle_gripper=False, segment_cells=True)
        with self.assertRaises(ValueError):
            toolkit_for(Host, "unused", segment_cells=True)

    def test_position_tolerance_is_used_by_servo_feedback_and_prompt(self):
        with TemporaryDirectory() as folder:
            tool = toolkit_for(Host, Path(folder) / "events.jsonl", position_tol=.001)()
            native = tool.robo.move_pose
            observed = []

            def move(*, tol, **kwargs):
                observed.append(tol)
                return native(**kwargs)

            tool.robo.move_pose = move
            t = tool._globals["robo"].move(delta=[.010, 0., 0.])
            self.assertEqual(observed, [.001])
            self.assertAlmostEqual(t.error_m, .002)
            self.assertFalse(t.reached)
            self.assertEqual(t.status, "not_reached")
            args = dict(task="align", steps=80, turns=12, seconds=360)
            self.assertIn("0.001 m and 0.05 rad", prompt(**args, position_tol=.001))
            self.assertIn("0.012 m and 0.05 rad", prompt(**args))

    def test_reject_invalid_or_relaxed_tolerances(self):
        for tol in (0, -1, .013, float("nan"), float("inf"), True):
            with self.subTest(tol=tol), self.assertRaises(ValueError):
                bind_rgb(Host(), position_tol=tol)

    def test_gripper_is_independent_and_latched(self):
        t = self.r.gripper(1)
        self.assertIsNone(t.reached)
        self.assertAlmostEqual(t.opening_delta, -.054)
        self.assertEqual(t.steps, 5)
        self.r.move(pose=[.1, 0, .99])
        self.r.gripper(-1)
        self.r.move(delta=[0, 0, .05])
        self.assertEqual(self.raw.calls, [("jaw", 1), ("move", 1), ("jaw", -1), ("move", -1)])
        self.assertEqual(self.m.search(action="gripper"), (t, self.m.read(2)))
        self.assertEqual(self.m.search(frame=1), (t, self.m.read(1)))
        self.assertEqual(self.m.search(since=t.time_s, until=t.time_s), (t,))
        self.assertEqual(self.m.read(1).before, t.after)

    def test_selective_look_cannot_modify_history(self):
        self.r.gripper(1)
        f = self.m.read(frame=0)
        self.raw.joints[0] = 8.
        self.assertEqual(f.state.joint_pos[0], 0.)
        with self.assertRaises(FrozenInstanceError):
            self.m.read().before = 33
        with self.assertRaises(ValueError):
            f.rgb.setflags(write=True)
        self.assertIsNot(f.rgb, self.m.read(frame=0).rgb)
        self.assertEqual(self.m.read(frame=0).rgb.shape, (9, 12, 3))
        self.look([0, 1], crop=(1, 1, 6, 6), zoom=2, marks=[(2, 2)])
        a, b = self.host.displayed
        self.assertEqual(a.shape, (10, 10, 3))
        np.testing.assert_array_equal(a[2, 2], [255, 0, 0])
        self.assertEqual(b[-1, -1, 0], 1)
        self.assertFalse(f.rgb.any())
        self.assertEqual(self.raw.ticks, 5)
        self.assertEqual(len(self.raw.images), 2)
        for kwargs in (dict(zoom=10), dict(crop=(-1, 2, 4, 6)), dict(marks=[(12, 2)])):
            with self.assertRaises(ValueError):
                self.look(0, **kwargs)

    def test_episodes_are_isolated(self):
        self.r.observe()
        self.r.gripper(-1)
        self.m.model_state["task"] = 1
        other = bind_rgb(Host())
        self.assertEqual(other.model_state, {})
        self.assertFalse(other.search())
        with self.assertRaises(KeyError):
            other.read(frame=0)
        with self.assertRaises(ValueError):
            bind_rgb(self.host)

    def test_validation_and_backend_rejection(self):
        for kwargs in ({}, dict(pose=[1]*3, delta=[1]*3), dict(delta=[0, 1, math.nan]),
                       dict(pose=[0, 1]), dict(delta=[math.inf, 0, 0])):
            with self.assertRaises(ValueError):
                self.r.move(**kwargs)
        with self.assertRaises(ValueError):
            self.r.gripper(0)
        with self.assertRaisesRegex(ValueError, "planar"):
            self.r.move(delta=[.4, 0, 0])
        t = self.m.read()
        self.assertEqual((t.status, t.error, t.steps, t.before, t.after), ("error", "ValueError", 0, 0, 0))
        self.raw.terminated = True
        self.raw.step += 1
        with self.assertRaises(RuntimeError):
            self.r.gripper(1)
        self.assertFalse(self.raw.calls)

    def test_step_limit_and_orientation_residual(self):
        def stalled(**kwargs):
            self.raw.ticks += 150
            self.raw.step += 1
            return NS(reached=True)
        self.raw.move_pose = stalled
        t = self.r.move(delta=[0, 0, 0, .2, 0])
        self.assertEqual((t.status, t.reached, t.error_m), ("step_limit", False, 0.))

    def test_partial_timeout_records_measured_end(self):
        def partial(**kwargs):
            self.raw.pos[2] -= .01
            self.raw.ticks += 3
            self.raw.step += 1
            raise TimeoutError()
        self.raw.move_pose = partial
        with self.assertRaises(TimeoutError):
            self.r.move(delta=[0, 0, -.08])
        t = self.m.read()
        self.assertEqual((t.status, t.after, t.steps), ("timeout", 1, 3))
        self.assertAlmostEqual(t.actual_delta[2], -.01)

        with self.assertRaises(RuntimeError):
            self.r.gripper(-1)

    def test_stale_recorder_disables_motion(self):
        def stale(**kwargs):
            self.raw.ticks += 4
        self.raw.move_pose = stale
        with self.assertRaises(RuntimeError):
            self.r.move(delta=[.03, 0, 0])
        self.assertIsNone(self.m.read().after)
        self.assertIsNone(self.m.read().actual_delta)
        self.assertEqual(self.m.read().steps, 4)
        with self.assertRaises(RuntimeError):
            self.r.gripper(1)

    def test_blocked_and_episode_stop_are_recorded(self):
        self.raw.move_pose = lambda **kw: NS(status="blocked")
        self.assertEqual(self.r.move(delta=[.03, 0, 0]).status, "blocked")
        class Stop(BaseException):
            pass
        def cancel(**kwargs):
            raise Stop()
        self.raw.move_pose = cancel
        with self.assertRaises(Stop):
            self.r.move(delta=[.03, 0, 0])
        self.assertEqual(self.m.read().error, "Stop")

    def test_no_steps_cannot_change_gripper_latch(self):
        self.raw.set_gripper = lambda **kw: None
        self.assertEqual(self.r.gripper(1).status, "no_steps")
        self.r.move(delta=[0, 0, .03])
        self.assertEqual(self.raw.calls, [("move", -1)])

    def test_missing_post_image_stops_further_motion(self):
        self.r.observe()
        def lost(*args, **kwargs):
            raise OSError()
        self.raw.image = lost
        with self.assertRaises(RuntimeError):
            self.r.gripper(1)
        t = self.m.read()
        self.assertIsNone(t.after)
        self.assertEqual(t.error, "OSError")
        self.assertAlmostEqual(t.opening_delta, -.054)
        with self.assertRaises(RuntimeError):
            self.r.move(delta=[.04, 0, 0])
        self.assertEqual(self.raw.calls, [("jaw", 1)])

    def test_toolkit_trace_contains_no_privileged_state(self):
        with TemporaryDirectory() as folder:
            trace = Path(folder) / "trace.jsonl"
            host = toolkit_for(Host, trace)()
            host._globals["robo"].gripper(1)
            events = [json.loads(line) for line in trace.read_text().splitlines()]
            self.assertEqual([e["event"] for e in events], ["frame", "frame", "transition"])
            self.assertEqual(events[-1]["cell"], 1)
            self.assertNotIn("secret", trace.read_text())
            self.assertIn("look", host.get_tools_spec()[0]["description"])

    def test_libero_rgb_only_recorder(self):
        server = NS(build_env_cfg=lambda: NS(init_params=NS(camera_depths=True)))
        disable_depth(server)
        self.assertFalse(server.build_env_cfg().init_params.camera_depths)
        raw = dict(robot0_eye_in_hand_image=np.arange(12, dtype=np.uint8).reshape(2, 2, 3),
                   robot0_joint_pos=np.arange(7), object_pos=[.3, .4, .5],
                   robot0_eef_pos=self.raw.pos, robot0_eef_quat=self.raw.quat, robot0_gripper_qpos=[0, 0])
        saved = {}
        @contextmanager
        def step(**kwargs):
            self.assertNotIn("object_pos", kwargs["state"])
            yield 0
        def render(**kwargs):
            self.assertFalse(kwargs["depth"])
            return raw["robot0_eye_in_hand_image"]
        env = NS(terminated=False, truncated=False, raw_obs=lambda: raw, get_task_language=lambda: "task",
                 render_camera=render)
        store = NS(save=lambda name, data, step: saved.update({name: data}), record_step=step, get=lambda i: i)
        tools = NS()
        read_joints = install_recorder(tools)
        tools.dump_state(NS(env=env), store)
        self.assertEqual(set(saved), {"wrist.png", "wrist_high.png"})
        self.assertEqual(read_joints(0), list(range(7)))
        np.testing.assert_array_equal(saved["wrist.png"], raw["robot0_eye_in_hand_image"][::-1])
        raw["agentview_image"] = 17 + raw["robot0_eye_in_hand_image"]
        def render_rgb(camera_name, height, width, depth):
            self.assertFalse(depth)
            return raw[camera_name + "_image"]
        env.render_camera = render_rgb
        install_recorder(tools, dual_rgb=True)
        saved.clear()
        tools.dump_state(NS(env=env), store)
        self.assertEqual(set(saved), {"wrist.png", "wrist_high.png", "agentview.png", "agentview_high.png"})
        for suffix in (".png", "_high.png"):
            np.testing.assert_array_equal(saved["agentview"+suffix], raw["agentview_image"][::-1])
            np.testing.assert_array_equal(saved["wrist"+suffix], raw["robot0_eye_in_hand_image"][::-1])
        raw["wrist_depth"] = np.ones((2, 2))
        with self.assertRaises(RuntimeError):
            tools.dump_state(NS(env=env), store)



class FeedbackHost(Host):
    """Simulate H2's per-Cell assembly, including explicit displays."""

    def __init__(self):
        super().__init__()
        self._displayed = self.displayed

    def _feedback(self, before, extra):
        images = list(self._displayed)
        self._displayed.clear()
        self._cell_index += 1
        return extra, images


class RetrievalTests(unittest.TestCase):
    def session(self, mode, **options):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = Path(folder.name) / "events.jsonl"
        host = toolkit_for(FeedbackHost, path, memory_mode=mode, **options)()
        def receipts():
            return [e for e in map(json.loads, path.read_text().splitlines()) if e["event"] == "retrieval"]
        return host, host._globals["robo"], receipts

    @staticmethod
    def stall(host, ticks=150):
        def move_pose(**kwargs):
            host.robo.step += 1
            host.robo.ticks += ticks
        host.robo.move_pose = move_pose

    def test_same_trigger_in_both_modes_and_no_extra_physics(self):
        for mode in ("M1", "M2"):
            h, r, receipts = self.session(mode)
            self.stall(h)
            t = r.move(delta=[.03, 0, 0])
            h._globals["look"](t.after)
            extra, images = h._feedback(None, {"stdout": "saved"})
            self.assertEqual(h.robo.ticks, 150)
            self.assertEqual(len(h.robo.images), 2)
            self.assertEqual(receipts()[0]["reason"], "step_limit")
            self.assertEqual(receipts()[0]["provided"], mode == "M2")
            self.assertEqual(extra["stdout"], "saved")
            if mode == "M1":
                self.assertEqual(len(images), 1)
                self.assertNotIn("interaction_memory", extra)
            else:
                evidence = extra["interaction_memory"]
                self.assertEqual(evidence["frame_to_image_index_zero_based"], {"1": 0, "0": 1})
                self.assertEqual(evidence["history"][0]["requested_delta_m"], (.03, 0., 0.))
                self.assertEqual(evidence["history"][0]["actual_delta_m"], (0., 0., 0.))
                self.assertEqual([int(a[0, 0, 0]) for a in images], [1, 0])
            self.assertEqual(h._feedback(None, {}), ({}, []))

    def test_progress_pair_and_one_packet_per_cell(self):
        h, r, receipts = self.session("M2")
        self.stall(h, ticks=8)
        r.move(pose=[.03, 0, 1])
        t = r.move(delta=[.04, 0, 0])
        h._globals["look"](t.before, crop=(0, 0, 4, 4))
        extra, images = h._feedback(None, {})
        self.assertEqual(extra["interaction_memory"]["reason"], "two_low_progress_moves")
        self.assertEqual(len(images), 4)
        self.assertEqual(len(receipts()), 1)
        self.assertEqual(receipts()[0]["added"], [0, 1, 2])
        self.assertEqual(receipts()[0]["transitions"], [0, 1])

    def test_sub_tolerance_no_progress_across_cells(self):
        h, r, receipts = self.session("M2")
        self.stall(h, ticks=0)
        r.move(delta=[.005, 0, 0])
        self.assertEqual(h._feedback(None, {}), ({}, []))
        r.move(delta=[.005, 0, 0])
        h._feedback(None, {})
        self.assertEqual(receipts()[0]["reason"], "two_low_progress_moves")

    def test_terminal_and_normal_actions_remain_quiet(self):
        h, r, receipts = self.session("M2")
        r.move(delta=[.03, 0, 0])
        r.gripper(1)
        self.assertEqual(h._feedback(None, {}), ({}, []))
        self.stall(h)
        r.move(delta=[.03, 0, 0])
        def end(**kwargs):
            h.robo.terminated = True
            h.robo.step += 1
        h.robo.move_pose = end
        r.move(delta=[.03, 0, 0])
        self.assertEqual(h._feedback(None, {}), ({}, []))
        self.assertEqual(receipts(), [])

    def test_gripper_no_op_and_reversed_motion(self):
        h, r, receipts = self.session("M2")
        h.robo.set_gripper = lambda **kw: None
        r.gripper(1)
        _, images = h._feedback(None, {})
        self.assertEqual(len(images), 1)
        self.assertEqual(receipts()[0]["reason"], "gripper_no_steps")
        def reversed_gap(**kw):
            h.robo.step += 1
            h.robo.ticks += 5
            h.robo.opening -= .005
        h.robo.set_gripper = reversed_gap
        r.gripper(-1)
        extra, images = h._feedback(None, {})
        self.assertEqual(len(images), 2)
        self.assertEqual(extra["interaction_memory"]["reason"], "opposite_gap_change")

    def gripper_session(self, gaps, *, budget=290, stop=None, mode="M2", segment=False):
        readings = iter(gaps)

        class Servo:
            _recording = True

            def _step_env(self, action):
                raise AssertionError("stationary gripper test")

            def move_pose(self, *args, **kwargs):
                raise AssertionError("stationary gripper test")

            def recorded_frame_count(self):
                return h.robo.ticks

            def set_gripper(driver, *, gripper, steps):
                self.assertEqual(steps, 1)
                h.robo.ticks += 1
                driver._last_obs_gripper = next(readings)
                h.robo.opening = driver._last_obs_gripper
                if stop in ("terminated", "truncated"):
                    setattr(h.robo, stop, True)
                return {stop: True} if stop else {}

        h, r, _ = self.session(mode, control_budget=budget, libero_tools=NS(LiberoPrimitives=Servo),
                               segment_cells=segment, adaptive_motion=segment, dual_rgb=segment,
                               joint_positions=lambda step: [0.]*7)
        servo = Servo()

        def call(**kwargs):
            h.robo.calls.append(("jaw", kwargs["gripper"]))
            try:
                servo.set_gripper(**kwargs)
                return NS()  # The H2 typed receipt omits extra fields.
            finally:
                h.robo.step += 1

        h.robo.set_gripper = call
        return h, r

    def test_segment_receipts_stop_on_empty_close_and_reset_next_cell(self):
        h, r = self.gripper_session([.02]*3 + [.08]*3 + [.001]*3 + [.08]*3, mode="M3", segment=True)
        self.assertTrue(r.gripper(1).ok)
        self.assertTrue(r.gripper(-1).ok)
        empty = r.gripper(1)
        self.assertFalse(empty.ok)
        with self.assertRaisesRegex(RuntimeError, "paused"):
            r.gripper(-1)
        self.assertEqual(h.robo.ticks, 9)
        self.assertEqual(r.observe("agentview").state.step, 3)
        packet, images = h._feedback(None, {"stdout": "ok"})
        self.assertEqual(packet["stdout"], "ok")
        self.assertTrue(packet["segment"]["paused"])
        self.assertEqual([a["ok"] for a in packet["segment"]["actions"]], [True, True, False])
        self.assertEqual(images, [])
        self.assertTrue(r.gripper(-1).ok)
        packet, _ = h._feedback(None, {})
        self.assertFalse(packet["segment"]["paused"])
        self.assertEqual(len(packet["segment"]["actions"]), 1)
        self.assertEqual(h._feedback(None, {}), ({}, []))

    def test_segment_stops_on_terminal_or_exhausted_budget(self):
        for stop, budget in (("terminated", 290), ("truncated", 290), (None, 3)):
            h, r = self.gripper_session([.02]*3, mode="M3", segment=True, stop=stop, budget=budget)
            self.assertFalse(r.gripper(1).ok)
            with self.assertRaisesRegex(RuntimeError, "paused"):
                r.gripper(-1)
            self.assertEqual(len(h.robo.calls), 1)
            packet, _ = h._feedback(None, {})
            segment = packet["segment"]
            if stop:
                self.assertTrue(segment[stop])
                self.assertIn("finish", segment["next"])
            else:
                self.assertNotIn("next", segment)

    def test_segment_end_during_unfinished_move_reports_environment_stop(self):
        h, r = self.gripper_session([.02]*3, mode="M3", segment=True)
        original = r.gripper(1)
        from dataclasses import replace
        h._segment.append(replace(original, action="move", status="not_reached", reached=False,
                                  terminated=True, truncated=False))
        packet, _ = h._feedback(None, {})
        segment = packet["segment"]
        self.assertEqual(segment["actions"][-1]["status"], "not_reached")
        self.assertTrue(segment["terminated"])
        self.assertIn("finish", segment["next"])
        self.assertNotIn("success", segment)

    def test_gripper_waits_for_measured_contact_in_one_action(self):
        h, r = self.gripper_session([.077, .073, .067, .061, .053, .046, .038, .030, .023,
                                      .02145, .02145, .02144], mode="M1")
        t = r.gripper(1)
        self.assertEqual((t.status, t.steps, t.control_steps_left), ("commanded", 12, 278))
        self.assertTrue(t.settled and t.holding)
        self.assertEqual(t.opening_m, .02144)
        self.assertEqual(len(h.robo.images), 2)
        self.assertEqual(len(h._globals["memory"].search()), 1)
        r.move(delta=[.06, 0, 0])
        self.assertEqual(h.robo.calls, [("jaw", 1), ("move", 1)])

    def test_stationary_gripper_empty_and_ambiguous(self):
        h, r = self.gripper_session([.00320, .00267, .00238, .00221] + [.0035]*3 + [.078]*3)
        close = r.gripper(1)
        self.assertEqual(close.steps, 4)
        self.assertIs(close.holding, False)
        uncertain = r.gripper(1)
        self.assertTrue(uncertain.settled)
        self.assertIsNone(uncertain.holding)
        opened = r.gripper(-1)
        self.assertIs(opened.holding, False)
        self.assertEqual((opened.steps, h.robo.ticks), (3, 10))

    def test_gripper_timeout_pauses_cell_and_supplies_evidence(self):
        h, r = self.gripper_session([.020, .022]*10)
        t = r.gripper(1)
        self.assertEqual((t.status, t.steps), ("settle_timeout", 20))
        self.assertFalse(t.settled)
        self.assertIsNone(t.holding)
        with self.assertRaisesRegex(RuntimeError, "motion paused"):
            r.move(delta=[0., .05, 0.])
        self.assertEqual(r.observe().id, t.after)
        extra, images = h._feedback(None, {})
        packet = extra["interaction_memory"]
        self.assertEqual(packet["reason"], "gripper_settle_timeout")
        self.assertTrue(packet["motion_paused_until_next_cell"])
        self.assertEqual(packet["control_steps_left"], 270)
        self.assertEqual(packet["history"][0]["opening_m"], .022)
        self.assertEqual(len(images), 2)
        r.move(delta=[.01, 0., 0.])
        self.assertEqual(h.robo.calls, [("jaw", 1), ("move", 1)])

    def test_gripper_honors_remaining_budget_and_stops_on_episode_end(self):
        h, r = self.gripper_session([.07, .06], budget=2)
        t = r.gripper(1)
        self.assertEqual((t.steps, t.control_steps_left, t.status), (2, 0, "settle_timeout"))
        self.assertEqual(h._feedback(None, {}), ({}, []))
        self.assertEqual(r.gripper(-1).status, "no_steps")
        self.assertEqual(h.robo.calls, [("jaw", 1)])
        for stop in ("terminated", "truncated"):
            h, r = self.gripper_session([.07], stop=stop)
            t = r.gripper(1)
            self.assertEqual((t.status, t.steps), (stop, 1))
            self.assertFalse(t.settled)
            self.assertIsNone(t.holding)
            self.assertEqual(h._feedback(None, {}), ({}, []))

    def test_gripper_fault_disables_motion(self):
        for gap, stop in [(.09, None), (.07, "interrupted")]:
            h, r = self.gripper_session([gap], stop=stop)
            with self.assertRaises(RuntimeError):
                r.gripper(1)
            self.assertEqual(h._globals["memory"].read().status, "error")
            with self.assertRaisesRegex(RuntimeError, "motion disabled"):
                r.gripper(-1)
            self.assertEqual(h.robo.ticks, 1)

    def test_control_horizon_suppresses_pending_feedback(self):
        h, r, receipts = self.session("M2", control_budget=150)
        self.stall(h)
        r.move(delta=[.06, 0, 0])
        self.assertEqual(h._feedback(None, {}), ({}, []))
        self.assertEqual(receipts(), [])

    def test_stall_pauses_same_cell_and_returns_one_pair(self):
        class Servo:
            _recording = True

            def recorded_frame_count(self):
                return h.robo.ticks

            def move_pose(self, xyz, *, max_steps, **kwargs):
                h.robo.ticks += max_steps
                return {"steps_used": max_steps}

        h, r, receipts = self.session("M3", control_budget=290, libero_tools=NS(LiberoPrimitives=Servo))
        servo = Servo()
        servo.env = NS(raw_obs=lambda: dict(robot0_eef_pos=h.robo.pos, robot0_eef_quat=h.robo.quat))

        def call(**kwargs):
            servo.move_pose(**kwargs)
            h.robo.step += 1
            return NS()  # H2's typed return drops custom fields.

        h.robo.move_pose = call
        t = r.move(delta=[.08, 0, 0])
        self.assertEqual((t.status, t.steps, t.reached), ("stalled", 40, False))
        for dispatch in (lambda: r.gripper(1), lambda: r.move(delta=[.02, 0, 0])):
            with self.assertRaisesRegex(RuntimeError, "motion paused"):
                dispatch()
        self.assertEqual(r.observe().id, t.after)
        self.assertEqual(len(h._globals["memory"].search()), 1)
        self.assertEqual(h.robo.ticks, 40)
        extra, images = h._feedback(None, {})
        packet = extra["interaction_memory"]
        self.assertTrue(packet["motion_paused_until_next_cell"])
        self.assertEqual(packet["control_steps_left"], 250)
        self.assertEqual(packet["history"][0]["status"], "stalled")
        self.assertEqual(len(images), 2)
        self.assertEqual(len(receipts()), 1)
        self.assertEqual(r.gripper(-1).status, "commanded")
        self.assertEqual(h._feedback(None, {}), ({}, []))

    def test_configuration_and_clipped_feedback(self):
        with self.assertRaisesRegex(ValueError, "LIBERO tools"):
            self.session("M3")
        with self.assertRaises(ValueError):
            self.session("M4")
        h, r, receipts = self.session("M2")
        self.stall(h, ticks=2)
        r.move(delta=[.06, 0, 0])
        h._globals["look"]([0, 1])
        extra, images = h._feedback(None, {"stdout": "x" * 25000})
        self.assertEqual(len(images), 2)
        self.assertEqual(receipts()[0]["added"], [])
        self.assertEqual(next(iter(extra)), "interaction_memory")


if __name__ == "__main__":
    unittest.main()
