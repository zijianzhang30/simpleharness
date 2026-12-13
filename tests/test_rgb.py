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
from simpleharness.libero_rgb import disable_depth, install_recorder, toolkit_for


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
        raw["wrist_depth"] = np.ones((2, 2))
        with self.assertRaises(RuntimeError):
            tools.dump_state(NS(env=env), store)


if __name__ == "__main__":
    unittest.main()
