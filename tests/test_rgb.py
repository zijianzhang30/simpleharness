from contextlib import contextmanager
from dataclasses import FrozenInstanceError
from io import BytesIO
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

from simpleharness import bind_rgb
from simpleharness.libero_rgb import LOOP_HINT, MODEL_HINT, disable_depth, install_recorder, prompt, toolkit_for
from simpleharness.geometry import Camera
from simpleharness.libero_rgb import DEPTH_HINT, WORLD_HINT, _metric_z, configure_depth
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

    def test_robot_model_is_opt_in_and_reads_are_isolated(self):
        args = dict(task="Test", steps=520, turns=40, seconds=7200, describe_body=True)
        self.assertEqual(prompt(**args, robot_model=True), prompt(**args) + MODEL_HINT)
        self.assertNotIn("robot_model", prompt(**args))
        with TemporaryDirectory() as folder, patch("simpleharness.libero_rgb.panda_model") as load:
            trace = Path(folder) / "events.jsonl"
            plain = toolkit_for(Host, trace)()
            self.assertFalse(hasattr(plain._globals["memory"], "robot_model"))
            load.assert_not_called()
            load.return_value = {"arm": [{"limits": (-1., 1.)}]}
            host = toolkit_for(Host, trace, robot_model=True)()
            self.assertEqual(set(vars(host._globals["robo"])), set(vars(self.r)))
            m = host._globals["memory"]
            m.robot_model()["arm"].clear()
            host._cell_index += 1
            self.assertEqual(m.robot_model()["arm"][0]["limits"], (-1., 1.))
            load.assert_called_once_with()
            self.assertEqual(host.robo.ticks, 0)
            self.assertEqual(host.robo.images, [])
            self.assertEqual(list(map(json.loads, trace.read_text().splitlines())),
                             [dict(event="robot_model_read", cell=i) for i in (1, 2)])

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

        raw["agentview_depth"] = np.array([[0., .5], [.9, 1.]])
        raw["robot0_eye_in_hand_depth"] = np.zeros((2, 2, 1))
        env.get_camera_meta = lambda **kw: dict(depth_near=.1, depth_far=1., extrinsic="secret")
        install_recorder(tools, dual_rgb=True, aligned_depth=True)
        saved.clear()
        tools.dump_state(NS(env=env), store)
        self.assertEqual(set(saved), {c + suffix for c in ("agentview", "wrist")
                                     for suffix in (".png", "_high.png", "_depth.npz")})
        np.testing.assert_allclose(saved["agentview_depth.npz"], [[.1/.19, np.nan], [.1, .1/.55]])
        np.testing.assert_allclose(saved["wrist_depth.npz"], .1)
        np.testing.assert_array_equal(saved["agentview.png"], raw["agentview_image"][::-1])

        pose = np.eye(4)
        env.get_camera_meta = lambda **kw: dict(depth_near=.1, depth_far=1.,
                                               intrinsic_K=np.eye(3), extrinsic_cam2world=pose)
        calibrated = install_recorder(tools, dual_rgb=True, aligned_depth=True, pixel_to_3d=True)
        tools.dump_state(NS(env=env), store)
        pose[0, 3] = 5.
        self.assertEqual(calibrated.camera("wrist", 0).back_project((1, 0), .1), (0., .1, .1))
        self.assertEqual(calibrated.camera("agentview", 0).width, 2)

        original = saved.copy()
        native = calibrated.camera("agentview", 0)
        for fit in (None, native):
            flipped = install_recorder(tools, dual_rgb=True, aligned_depth=True, pixel_to_3d=True,
                                       fixed_agentview=fit, mirror_agentview=True)
            tools.dump_state(NS(env=env), store)
            for name, data in original.items():
                expected = data[:, ::-1] if name.startswith("agentview") else data
                np.testing.assert_array_equal(saved[name], expected)
            cam = flipped.camera("agentview", 0)
            xyz = cam.back_project((1, 1), .1)
            np.testing.assert_allclose(xyz, (0 if fit else 5, .1, .1))
            np.testing.assert_allclose(cam.project(xyz), (1, 1, .1))
            self.assertFalse(native.mirror_columns)

    def test_mirrored_agentview_geometry(self):
        from simpleharness.measure import measure_region
        from simpleharness.heightmap import heightmap
        k = [[100, .2, 5.1], [0, 98, 4.2], [0, 0, 1]]
        a = Camera(k, np.eye(4), 12, 9)
        b = Camera(k, np.eye(4), 12, 9, mirror_columns=True)
        depth = np.linspace(.6, .8, 108).reshape(9, 12)
        for row, col in [(0, 0), (8, 11), (3.7, 6.1)]:
            point = a.back_project((row, col), .7)
            np.testing.assert_allclose(b.project(point), (row, 11-col, .7), atol=1e-12)
            np.testing.assert_allclose(b.back_project((row, 11-col), .7), point)
        left = measure_region(a, depth, (0, 0, 9, 7))[2]
        right = measure_region(b, depth[:, ::-1], (0, 5, 9, 12))[2]
        np.testing.assert_allclose(left.center, right.center)
        np.testing.assert_allclose(heightmap(a, depth, (0, 0)).z,
                                   heightmap(b, depth[:, ::-1], (0, 0)).z)

    def test_projection_is_opt_in(self):
        args = dict(task="Test", steps=520, turns=40, seconds=7200)
        self.assertEqual(prompt(**args, aligned_depth=True, pixel_to_3d=True), prompt(**args) + WORLD_HINT)
        self.assertNotIn("pixel_to_3d", prompt(**args, aligned_depth=True))
        with self.assertRaises(ValueError):
            prompt(**args, pixel_to_3d=True)
        with self.assertRaises(ValueError):
            install_recorder(NS(), pixel_to_3d=True)
        with self.assertRaises(ValueError):
            toolkit_for(Host, "unused", joint_positions=install_recorder(NS(), aligned_depth=True),
                        aligned_depth=True, pixel_to_3d=True)
        with self.assertRaises(ValueError):
            bind_rgb(Host(), camera_reader=lambda name, step: None)

    def test_point_queries_without_heightmap(self):
        h = Host()
        cam = Camera(np.eye(3), np.eye(4), 12, 9)
        bind_rgb(h, camera_reader=lambda name, step: cam, enable_heightmap=False,
                 depth_reader=lambda name, step: np.ones((9, 12)))
        api = h._globals["robo"]
        self.assertFalse(hasattr(api, "heightmap"))
        self.assertFalse(hasattr(api, "measure"))
        self.assertEqual(api.pixel_to_3d(api.observe().id, (2, 3)), (3., 2., 1.))
        self.assertEqual(h.robo.ticks, 0)

    def test_measure_uses_saved_camera_and_does_not_record_motion(self):
        def camera(name, step):
            pose = np.eye(4)
            pose[0, 3] = step if name == "wrist" else 10
            return Camera(np.eye(3), pose, 12, 9)

        h, events = Host(), []
        mem = bind_rgb(h, camera_reader=camera, dual_rgb=True, region_measure=True,
                       enable_heightmap=False, depth_reader=lambda name, step: np.ones((9, 12)),
                       record=events.append)
        api = h._globals["robo"]
        t = api.move(delta=[.01, 0, 0])
        fixed = mem.read(frame=t.before, camera="agentview")
        ticks = h.robo.ticks
        for fid, dx in ((t.after, 1), (fixed.id, 10), (t.before, 0)):
            region = api.measure(fid, (1, 2, 4, 7))
            self.assertEqual(region.center, (4.+dx, 2., 1.))
            self.assertEqual(events[-1]["frame"], fid)
            self.assertEqual(events[-1]["n"], 15)
            self.assertNotIn("points", events[-1])
        self.assertIsNone(api.measure(fixed.id, (0, 0, 1, 1)))
        self.assertEqual(events[-1]["n"], 0)
        self.assertEqual((mem.search(), h.robo.ticks), ((t,), ticks))
        self.assertFalse(hasattr(api, "heightmap"))

    def test_world_marks_on_saved_rgb_without_depth(self):
        def camera(name, step):
            pose = np.eye(4)
            pose[0, 3] = step if name == "wrist" else 2.
            return Camera(np.eye(3), pose, 12, 9)

        h, events = Host(), []
        bind_rgb(h, camera_reader=camera, world_marks=True, record=events.append, dual_rgb=True)
        api, look = h._globals["robo"], h._globals["look"]
        self.assertFalse(hasattr(api, "pixel_to_3d"))
        old = api.observe()
        global_view = api.observe("agentview")
        t = api.move(delta=[.01, 0, 0])
        before = h.robo.ticks
        xy = look([old.id, global_view.id, t.after], world=[(6.,4.,1.), (0,0,-1), (50,0,1)],
                  crop=(1,2,8,10), zoom=2)
        self.assertEqual(xy, (((4,6),None,None), ((4,4),None,None), ((4,5),None,None)))
        for image,col in zip(h.displayed, (6,4,5)):
            self.assertEqual(tuple(image[6,2*(col-2)]), (0,255,255))
        self.assertFalse(old.rgb.any())
        self.assertEqual(events[-1]["event"], "world_marks")
        self.assertEqual(h.robo.ticks, before)
        for invalid in ([], [(1,2)], [(1,2,float("nan"))], [(0,1,1)]*33):
            with self.assertRaises(ValueError):
                look(old.id, world=invalid)
        self.assertEqual(len(h.displayed), 3)

    def test_world_marks_and_reach_checks_are_independent(self):
        from simpleharness.libero_rgb import WORLD_MARKS_HINT, DRY_RUN_HINT
        opts = dict(steps=520, turns=40, seconds=7200, adaptive_motion=True, dual_rgb=True,
                    aligned_depth=True, pixel_to_3d=True, paired_cells=True, segment_cells=True,
                    six_dof=True, enable_heightmap=False)
        baseline = prompt("test", **opts)
        for flag, hint in [("world_marks", WORLD_MARKS_HINT), ("dry_run_moves", DRY_RUN_HINT)]:
            text = prompt("test", **opts, **{flag: True})
            self.assertEqual(text.count(hint), 1)
            self.assertEqual(text.replace(hint, ""), baseline)

    def test_projection_uses_historical_pose_and_camera(self):
        def camera(name, step):
            pose = np.eye(4)
            pose[0, 3] = step if name == "wrist" else 7.
            return Camera([[2, 0, 1], [0, 4, 2], [0, 0, 1]], pose, 12, 9)

        def depth(name, step):
            z = np.full((9, 12), .5 + step)
            z[0, 0] = np.nan
            return z

        h, events = Host(), []
        m = bind_rgb(h, dual_rgb=True, camera_reader=camera, depth_reader=depth, record=events.append)
        r = h._globals["robo"]
        f = r.observe()
        t = r.move(delta=[.01, 0, 0])
        old_global = m.read(frame=t.before, camera="agentview")
        self.assertEqual(r.pixel_to_3d(t.after, (6, 3)), (2.5, 1.5, 1.5))
        self.assertEqual(r.pixel_to_3d(f.id, (6, 3)), (.5, .5, .5))
        self.assertEqual(r.pixel_to_3d(old_global.id, (4, 3)), (7.5, .25, .5))
        self.assertIsNone(r.pixel_to_3d(f.id, (0, 0)))
        for fid, xy, z in [(t.after, (2.5, 1.5), 1.5), (f.id, (.5, .5), .5),
                           (old_global.id, (7.5, .25), .5)]:
            grid = r.heightmap(fid, xy, n=5)
            self.assertEqual(grid.z[2, 2], z)
            self.assertEqual(grid.xy(2, 2), xy)
        self.assertEqual([e["step"] for e in events if e["event"] == "heightmap"], [1, 0, 0])
        with self.assertRaises(ValueError):
            r.heightmap(-1, (0, 0))
        self.assertEqual(h.robo.ticks, 4)
        self.assertEqual([e["step"] for e in events if e["event"] == "pixel_to_3d"], [1, 0, 0, 0])
        self.assertFalse(any(e["event"] == "depth_read" for e in events))
        json.dumps(events, allow_nan=False)
        for fid, rc in [(-1, (1, 1)), (f.id, (-1, 0)), (f.id, (9, 0)), (f.id, (3, 12)),
                        (f.id, (1.5, 3)), (True, (1, 1)), (0, (1, np.bool_(False)))]:
            with self.assertRaises((TypeError, ValueError)):
                r.pixel_to_3d(fid, rc)

    def test_carry_views_keep_fixed_first_and_use_saved_pose(self):
        for has_wrist in (False, True):
            def camera(name, step):
                if name == "wrist" and not has_wrist:
                    raise ValueError("wrist calibration unavailable")
                pose = np.eye(4)
                pose[0, 3] = 7. if name == "agentview" else step
                return Camera(np.eye(3), pose, 12, 9)

            def depth(name, step):
                return np.full((9, 12), step + (1. if name == "agentview" else 3.))

            host = Host()
            bind_rgb(host, dual_rgb=True, camera_reader=camera, depth_reader=depth)
            robot = host._globals["robo"]
            anchor = robot.state()
            robot.move(delta=[.04, 0, 0])
            old, new = host._carry_views(anchor, robot.state())
            self.assertEqual([z[0, 0] for _, z in old], [1., 3.] if has_wrist else [1.])
            self.assertEqual([z[0, 0] for _, z in new], [2., 4.] if has_wrist else [2.])
            self.assertEqual(new[0][0].camera_to_world[0, 3], 7.)
            if has_wrist:
                self.assertEqual(old[1][0].camera_to_world[0, 3], 0.)
                self.assertEqual(new[1][0].camera_to_world[0, 3], 1.)
            self.assertEqual(host.robo.ticks, 4)

    def test_depth_buffer_checks(self):
        server = NS(build_env_cfg=lambda: NS(init_params=NS(camera_depths=False)))
        configure_depth(server, True)
        self.assertTrue(server.build_env_cfg().init_params.camera_depths)
        meta = dict(depth_near=.02, depth_far=5.)
        for buffer, params in [(None, meta), (np.zeros((2, 3)), meta), (np.zeros((2, 2)), {}),
                               (np.ones((2, 2)), meta), (np.zeros((2, 2)), dict(depth_near=2, depth_far=1))]:
            with self.assertRaises(ValueError):
                _metric_z(buffer, (2, 2), params)

    def test_depth_is_optional_read_only_and_frame_local(self):
        args = dict(task="Test", steps=520, turns=40, seconds=7200, dual_rgb=True)
        self.assertEqual(prompt(**args, aligned_depth=True), prompt(**args) + DEPTH_HINT)
        self.assertFalse(hasattr(self.r.observe(), "depth"))
        def artifact(name, *, step):
            self.assertIn(name, ("wrist_depth.npz", "agentview_depth.npz"))
            z = np.full((9, 12), step + (.5 if name.startswith("wrist") else 1.5))
            z[0, :3] = [0, -1, np.inf]
            buf = BytesIO()
            np.savez(buf, array=z)
            return buf.getvalue()
        with TemporaryDirectory() as folder:
            trace = Path(folder) / "events.jsonl"
            host = toolkit_for(Host, trace, dual_rgb=True, aligned_depth=True)()
            host.robo.artifact = artifact
            robot, m = host._globals["robo"], host._globals["memory"]
            self.assertEqual(set(vars(robot)), {"state", "observe", "move", "gripper"})
            f = robot.observe("wrist")
            self.assertNotIn("depth_read", trace.read_text())
            z = f.depth
            self.assertTrue(np.isnan(z[0, :3]).all())
            self.assertEqual(z[2, 4], .5)
            with self.assertRaises(ValueError):
                z.setflags(write=True)
            self.assertIsNot(z, f.depth)
            self.assertEqual(z.shape, f.rgb.shape[:2])
            self.assertEqual(host.robo.ticks, 0)
            t = robot.move(delta=[.01, 0, 0])
            self.assertEqual(m.read(frame=t.before, camera="agentview").depth[4, 5], 1.5)
            self.assertEqual(m.read(frame=t.after).depth[4, 5], host.robo.step + .5)
            self.assertEqual(m.read(frame=f.id).depth[4, 5], .5)
            events = [json.loads(line) for line in trace.read_text().splitlines()]
            self.assertEqual(sum(e["event"] == "depth_read" for e in events), 5)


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


class PairedCellTests(unittest.TestCase):
    def setUp(self):
        from simpleharness.cells import CellObservations
        self.obs = CellObservations()
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.file = Path(folder.name) / "events.jsonl"

    def session(self, **kw):
        class DistinctViews(FeedbackHost):
            def __init__(self):
                super().__init__()
                self.robo.image = lambda camera, **opts: np.full(
                    (9, 12, 3), opts["step"] + (100 if camera == "agentview" else 0), np.uint8)
        return toolkit_for(DistinctViews, self.file, dual_rgb=True, cell_observations=self.obs, **kw)()

    def test_initial_pair_order_and_no_privileged_state(self):
        h = self.session(describe_body=True)
        self.assertEqual(self.obs.initial["frames"], [1, 0])
        state = self.obs.initial["state"]
        self.assertEqual(len(state["pose6"]), 6)
        self.assertIn("jaw_axis", state)
        self.assertNotIn("object_names", state)
        self.assertEqual([s["name"] for s in h.get_tools_spec()], ["python", "finish"])
        self.assertEqual(h.robo.ticks, 0)
        with self.assertRaisesRegex(RuntimeError, "fresh observations"):
            self.session()

    def test_history_and_explicit_look(self):
        h = self.session()
        r = h._globals["robo"]
        for _ in range(6):
            r.move(delta=[.03, 0, 0])
        h._globals["look"](1, crop=(0, 0, 3, 3))
        result, imgs = h._feedback(None, {"stdout": "ready"})
        self.assertEqual(result["stdout"], "ready")
        obs = result["observation"]
        self.assertEqual([x["id"] for x in obs["transitions"]], [1, 2, 3, 4, 5])
        self.assertEqual(len(h._globals["memory"].search()), 6)
        self.assertEqual(obs["frames"], [13, 12])
        self.assertEqual([im[0,0,0] for im in imgs], [106, 6, 100])
        self.assertEqual(imgs[2].shape, (3, 3, 3))
        self.assertEqual(h.robo.ticks, 24)
        json.dumps(result, allow_nan=False)

    def test_stall_pauses_and_reviews_once(self):
        self.check_stall_feedback(False)

    def test_recovery_hint_reuses_existing_stall_feedback(self):
        self.check_stall_feedback(True)

    def check_stall_feedback(self, enabled):
        self.obs.stall_recovery_hint = enabled
        class Servo:
            _recording = True

            def recorded_frame_count(self):
                return h.robo.ticks

            def move_pose(self, xyz, *, max_steps, **kw):
                h.robo.ticks += max_steps
                return {"steps_used": max_steps}

        h = self.session(memory_mode="M3", control_budget=290, libero_tools=NS(LiberoPrimitives=Servo))
        driver = Servo()
        driver.env = NS(raw_obs=lambda: dict(robot0_eef_pos=h.robo.pos, robot0_eef_quat=h.robo.quat))

        def move(**kw):
            driver.move_pose(**kw)
            h.robo.step += 1
            return NS()

        h.robo.move_pose = move
        robot = h._globals["robo"]
        self.assertEqual(robot.move(delta=[.08, 0, 0]).status, "stalled")
        with self.assertRaisesRegex(RuntimeError, "motion paused"):
            robot.gripper(1)
        result, views = h._feedback(None, {})
        review = result["observation"]["review"]
        self.assertEqual(review["requested_xyz_mm"], [80, 0, 0])
        self.assertEqual(review["actual_xyz_mm"], [0, 0, 0])
        self.assertEqual([int(f[0,0,0]) for f in views], [101, 1, 100, 0])
        self.assertNotIn("interaction_memory", result)
        second, views = h._feedback(None, {"exception": "SyntaxError"})
        self.assertNotIn("review", second["observation"])
        self.assertEqual(len(views), 2)
        self.assertEqual(h.robo.ticks, 40)
        self.assertNotIn("recovery", result["observation"])
        for expected in [enabled, False]:
            self.assertEqual(robot.move(delta=[.08, 0, 0]).status, "stalled")
            result, views = h._feedback(None, {})
            self.assertEqual("recovery" in result["observation"], expected)
            self.assertEqual(len(views), 2)
            if expected:
                self.assertEqual([m["id"] for m in result["observation"]["recovery"]["moves"]], [0, 1])
                self.assertNotIn("recovery", h._feedback(None, {})[0]["observation"])
        self.assertEqual(h.robo.ticks, 120)

    def test_h2_persistent_python(self):
        try:
            from pyrualean.arms import ArmToolkit
            from pyrualean._backend import Ledger
        except ModuleNotFoundError as exc:
            if exc.name == "pyrualean":
                self.skipTest("needs the optional H2 host")
            raise
        robot = Robot()
        robot._ledger = Ledger()
        robot._reported_success = lambda: False
        robot._take_show_requests = lambda: []
        h = toolkit_for(ArmToolkit, self.file, dual_rgb=True, cell_observations=self.obs)(
            robot, arm="cells", workspace=self.file.parent, max_turns=4, images="none", feedback="pure")
        self.assertEqual({s["name"] for s in h.get_tools_spec()}, {"python", "finish"})
        first = h.execute_tool("python", {"code": (
            "d = [.03, 0, 0]\n"
            "t = robo.move(delta=d)\n"
            "if t.ok: t = robo.move(delta=d)\n"
            "memory.model_state['saved'] = t.after")})
        self.assertFalse(first.result.get("exception") or first.result.get("error"), first.result)
        self.assertEqual(len(first.result["observation"]["transitions"]), 2)
        self.assertEqual(len(first.images), 2)
        self.assertEqual(robot.ticks, 8)
        second = h.execute_tool("python", {"code": (
            "assert t.after == memory.model_state['saved']\n"
            "look(t.before)\n"
            "d[0]")})
        self.assertEqual(second.result["value"], "0.03")
        self.assertEqual(len(second.images), 3)
        self.assertEqual(robot.ticks, 8)
        json.dumps(second.result, allow_nan=False)
        self.assertFalse(h.execute_tool("finish", {"status":"done"}).result["environment_terminated"])

    def test_motion_budget_is_independent_of_heightmap(self):
        from simpleharness.trajectory import motion_budget_hint
        options = dict(steps=520, turns=40, seconds=7200, adaptive_motion=True, dual_rgb=True,
                       aligned_depth=True, pixel_to_3d=True, paired_cells=True, segment_cells=True,
                       six_dof=True, enable_heightmap=False)
        baseline = prompt("test", **options)
        cost = prompt("test", **options, show_motion_budget=True)
        self.assertIn("pixel_to_3d", baseline)
        self.assertNotIn("heightmap", cost)
        self.assertEqual(cost.count(motion_budget_hint()), 1)
        self.assertEqual(cost.replace(motion_budget_hint(), ""), baseline)
        with self.assertRaises(ValueError):
            prompt("test", steps=520, turns=40, seconds=7200, show_motion_budget=True)

    def test_native_prompt(self):
        text = prompt("task", steps=520, turns=38, seconds=7200, adaptive_motion=True,
                      dual_rgb=True, aligned_depth=True, pixel_to_3d=True, paired_cells=True,
                      segment_cells=True, six_dof=True)
        for required in ("38 Python calls", "python tool", "finish", "pixel_to_3d", "heightmap", "pose6", "t.ok"):
            self.assertIn(required, text)
        for old in ("numbered JSON", "planned_end", "IN_FLIGHT", "high-resolution", "You choose which"):
            self.assertNotIn(old, text)
        with self.assertRaises(ValueError):
            toolkit_for(FeedbackHost, self.file, cell_observations=self.obs)


class RetrievalTests(unittest.TestCase):
    def test_recovery_history_is_bounded_and_reset_on_success(self):
        h, r, receipts = self.session("M2", adaptive_memory=True, dual_rgb=True)
        original = h.robo.move_pose
        h.robo.image = lambda camera, **kw: np.full((3, 3, 3), kw["step"] + (100 if camera == "agentview" else 0), np.uint8)
        self.stall(h)
        for i in range(4):
            r.move(delta=[.03, 0., 0.])
            extra, images = h._feedback(None, {})
        evidence = extra["interaction_memory"]
        self.assertEqual([v["id"] for v in evidence["history"]], [1, 2, 3])
        self.assertEqual(evidence["attempt_steps"], 450)
        self.assertEqual([im[0,0,0] for im in images], [1, 4, 104])
        self.assertEqual(receipts()[-1]["views_by_image_index"]["2"]["camera"], "agentview")
        h.robo.move_pose = original
        r.move(delta=[0., .03, 0.])
        self.assertEqual(h._feedback(None, {}), ({}, []))
        self.stall(h)
        r.move(delta=[.03, 0., 0.])
        h._feedback(None, {})
        self.assertEqual(receipts()[-1]["transitions"], [5])

    def test_optional_birdview_only_during_recovery(self):
        calls = []
        def read(step):
            return [0.] * 7
        def bird(step):
            calls.append(step)
            return np.full((9,12,3), 55, np.uint8)
        read.birdview = bird
        h, r, receipts = self.session("M2", adaptive_memory=True, recovery_birdview=True, joint_positions=read)
        r.move(delta=[.03,0,0])
        h._feedback(None,{})
        self.assertFalse(calls)
        self.stall(h, ticks=8)
        r.move(delta=[.03, 0, 0])
        _, images = h._feedback(None,{})
        self.assertEqual(calls, [2])
        self.assertEqual(h.robo.ticks, 12)
        self.assertEqual(images[-1][0,0,0],55)
        self.assertEqual(receipts()[-1]["views_by_image_index"]["2"]["camera"], "birdview")

    def test_prompt_options_are_additive(self):
        from simpleharness.libero_rgb import BIRDVIEW_HINT
        from simpleharness.diagnostics import DIAGNOSIS_HINT, EMBODIMENT_HINT, MEMORY_HINT
        args = dict(task="Test", steps=520, turns=40, seconds=7200, adaptive_motion=True)
        text = prompt(**args, motion_diagnostics=True, embodiment=True,
                      adaptive_memory=True, recovery_birdview=True)
        self.assertEqual(text, prompt(**args)+DIAGNOSIS_HINT+EMBODIMENT_HINT+MEMORY_HINT+BIRDVIEW_HINT)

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

    def gripper_session(self, gaps, *, budget=290, stop=None, mode="M2", segment=False, confirm_open=False):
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
                               segment_cells=segment, adaptive_motion=segment, dual_rgb=segment, confirm_open=confirm_open,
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

    def test_confirm_open_waits_past_stable_grasp_width(self):
        # A reversal can start with a plateau, even though the fingers will open.
        gaps = [.02944, .02953, .02961, .02982, .03257, .03758, .04390,
                .05095, .05842, .06612, .07132, .07426, .07591, .07683,
                .07735, .07764, .07780]
        h, r = self.gripper_session([.0295]*3 + gaps, mode="M3", segment=True, confirm_open=True)
        self.assertTrue(r.gripper(1).ok)
        opened = r.gripper(-1)
        self.assertTrue(opened.ok and opened.settled)
        self.assertIs(opened.holding, False)
        self.assertEqual((opened.steps, h.robo.ticks), (17, 20))
        self.assertEqual(len(h._globals["memory"].search()), 2)
        _, legacy = self.gripper_session(gaps, mode="M3", segment=True)
        self.assertEqual(legacy.gripper(-1).steps, 3)

    def test_confirm_open_timeout_respects_both_limits_and_pauses(self):
        for budget in (6, 100):
            h, r = self.gripper_session([.029]*20, budget=budget, mode="M3", segment=True, confirm_open=True)
            t = r.gripper(-1)
            self.assertEqual((t.status, t.steps, h.robo.ticks), ("settle_timeout", min(20, budget), min(20, budget)))
            self.assertFalse(t.ok or t.settled)
            self.assertIsNone(t.holding)
            with self.assertRaisesRegex(RuntimeError, "paused"):
                r.gripper(1)

    def test_confirm_open_accepts_open_gap_and_honors_episode_end(self):
        _, r = self.gripper_session([.070]*3, mode="M3", segment=True, confirm_open=True)
        self.assertTrue(r.gripper(-1).ok)
        for stop in ("terminated", "truncated"):
            _, r = self.gripper_session([.029], mode="M3", segment=True, confirm_open=True, stop=stop)
            t = r.gripper(-1)
            self.assertEqual((t.status, t.steps, t.ok), (stop, 1, False))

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
