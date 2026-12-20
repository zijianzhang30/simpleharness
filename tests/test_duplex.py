import json
from threading import Event, current_thread
from types import SimpleNamespace as NS
import unittest

from simpleharness.duplex import Duplex, rows


def cmd(i, row):
    return json.dumps([i, row]) + "\n"


FLY = ["fly", [[.04, 0., 0.], [.08, 0., 0.]]]


class Arm:
    def __init__(self):
        self.owner = current_thread()
        self.status = "reached"
        self.holding = False
        self.terminated = False
        self.gap = .08
        self.moves = []
        self.pos = (0., 0., 0.)
        self.on_move = lambda: None

    def state(self):
        assert current_thread() is self.owner
        return NS(step=len(self.moves), eef_pos=self.pos, eef_pitch=0., eef_yaw=0.,
                  gripper_opening=self.gap, terminated=self.terminated, truncated=False)

    def move(self, pose, **opts):
        assert current_thread() is self.owner
        self.moves.append((pose, opts))
        self.pos = pose
        self.on_move()
        return NS(id=len(self.moves), ok=self.status=="reached", terminated=self.terminated,
                  truncated=False, holding=self.holding, steps=1, status=self.status,
                  preflight="verified", tolerance_m=.012, control_steps_left=30)

    def gripper(self, command):
        raise AssertionError("unexpected gripper command")


class Streaming(unittest.TestCase):
    def setUp(self):
        self.arm = Arm()
        self.log = []

    def launch(self, planner, turns=2, **kw):
        def snapshot(state, target, reason):
            self.assertIs(current_thread(), self.arm.owner)
            return state.step, target, reason
        d = Duplex(self.arm, planner, snapshot, record=self.log.append, **kw)
        return d.run(turns=turns, seconds=3)

    def test_partial_frame(self):
        def fragments():
            yield '[0,["pose",[0.0'
            yield '1,0,0]]]\n'
            raise AssertionError("must emit before reading next row")
        self.assertEqual(next(rows(fragments())), ("pose", (.01,0.,0.), 1.))

    def test_invalid(self):
        for text in ["[0", "hello", cmd(1, FLY), cmd(0, FLY)+cmd(1, ["open"]),
                     cmd(0, ["pose", [1., 2., float("nan")]]), cmd(0, ["fly", []]),
                     cmd(0, ["fly", [[1,2,3],[1,2,3,4,5]]]), " "*8193,
                     cmd(0, ["cell", "print(1)"])+cmd(1, ["close"])]:
            with self.subTest(text=text[:50]), self.assertRaises(ValueError):
                list(rows([text]))

    def test_stream_then_async(self):
        issued, draft = Event(), Event()
        def planner(snapshot, cancelled, deadline):
            self.assertIsNot(current_thread(), self.arm.owner)
            if snapshot[1]:
                draft.set()
                yield cmd(0, ["fly", [[.12, 0., 0.]]])
            else:
                yield cmd(0, ["pose", [.02,0.,0.]])
                self.assertTrue(issued.wait(1))
                yield cmd(1, FLY)
        def move():
            if len(self.arm.moves)==1:
                issued.set()
            if len(self.arm.moves)==2:
                self.assertTrue(draft.wait(1))
        self.arm.on_move = move
        self.launch(planner)
        self.assertEqual(len(self.arm.moves), 3)
        self.assertTrue(self.log[0]["early"])
        self.assertEqual(self.arm.moves[1][1]["via"], ((.04,0.,0.),))

    def test_broken_stream_never_runs_tail(self):
        tick = Event()
        self.arm.on_move = tick.set
        def planner(*args):
            yield cmd(0, ["pose", [.02,0,0]])
            assert tick.wait(1)
            yield '[1,["close"'
            raise ConnectionError("cut off")
        with self.assertRaises(ConnectionError):
            self.launch(planner)
        self.assertEqual(len(self.arm.moves), 1)

    def test_stall_slip_or_state_change_discards_draft(self):
        for attr, value in [("status","stalled"), ("gap",.05), ("holding",None),
                            ("pos",(.06,0.,0.)), ("terminated",True)]:
            with self.subTest(attr=attr):
                self.arm = Arm()
                def planner(*args):
                    yield cmd(0, FLY)
                self.arm.on_move = lambda: setattr(self.arm, attr, value)
                self.launch(planner)
                self.assertEqual(len(self.arm.moves), 1)

    def test_gripper_in_draft_is_never_sent(self):
        def planner(s,*args):
            yield cmd(0, ["close"] if s[1] else FLY)
        with self.assertRaises(ValueError):
            self.launch(planner)
        self.assertEqual(len(self.arm.moves), 1)

    def test_cells_must_be_complete_and_isolated(self):
        called = []
        def planner(*args):
            yield cmd(0, ["cell", "x = 3"])
            self.assertFalse(called)
            yield cmd(1, ["close"])
        with self.assertRaises(ValueError):
            self.launch(planner, cell=called.append)
        self.assertFalse(called)

    def test_no_overlap_mode(self):
        done = Event()
        def planner(*args):
            yield cmd(0, FLY).strip()
            done.set()
        self.arm.on_move = lambda: self.assertTrue(done.is_set())
        self.launch(planner, stream=False, prefetch=False, turns=1)
        self.assertFalse(self.log[0]["early"])

    def test_changed_during_planning(self):
        def planner(*args):
            self.arm.gap = .04
            yield cmd(0, FLY)
        self.launch(planner, turns=1)
        self.assertFalse(self.arm.moves)

    def test_invalid_cell_replans_without_guessing(self):
        seen = []
        def planner(s,*_):
            seen.append(s)
            if len(seen) == 1:
                yield cmd(0, ["cell", "never_run()"]).strip() + "]"
            else:
                yield cmd(0, ["finish"])
        status = self.launch(planner, recover_invalid=True, cell=lambda _: self.fail())
        self.assertEqual(status, "finish")
        self.assertIn("Rejected invalid format", seen[-1][2])
        self.assertEqual(len(seen), 2)
        self.assertEqual(self.arm.moves, [])

    def test_step_id_is_not_control_ticks(self):
        for reported in [9, 8]:
            with self.subTest(reported=reported):
                self.arm = Arm()
                send = self.arm.move
                def move(**options):
                    result = send(**options)
                    result.steps = reported
                    return result
                self.arm.move = move
                def planner(*args):
                    yield cmd(0, FLY)
                self.launch(planner, control_steps=lambda: 9*len(self.arm.moves))
                self.assertEqual(len(self.arm.moves), 2 if reported == 9 else 1)

    def test_wait_does_not_move(self):
        def planner(s, *args):
            yield cmd(0, ["wait"] if s[1] else FLY)
        self.launch(planner)
        self.assertEqual(len(self.arm.moves), 1)

    def test_close_cannot_execute_incomplete(self):
        def planner(*args):
            yield '[0,["close"]'
        with self.assertRaises(ValueError):
            self.launch(planner)
        self.assertFalse(self.arm.moves)

    def test_fresh_cell_waits_for_verified_end(self):
        actions = []
        def planner(*args):
            yield cmd(0, ["cell", "x = 2"])
            self.assertFalse(actions)
        self.launch(planner, turns=1, cell=actions.append)
        self.assertEqual(actions, ["x = 2"])


class Flight(unittest.TestCase):
    def test_blend_and_caps(self):
        from simpleharness.trajectory import ThroughProfile, DT, LINEAR_SPEED, ANGULAR_SPEED
        import numpy as np
        for speed in (.2, .7, 1.):
            current = np.array([0,0,0,0,3.10])
            via = np.array([.08,0,0,0,-3.12])
            goal = np.array([.15,.025,0,0,-3.03])
            path = ThroughProfile(current,[via,goal],speed,.012)
            v = np.diff([path.at(i) for i in range(-1,path.steps+2)],axis=0)/DT
            self.assertLessEqual(max(np.linalg.norm(v[:,:3],axis=1)), LINEAR_SPEED*speed+1e-8)
            self.assertLessEqual(max(np.linalg.norm(v[:,3:],axis=1)), ANGULAR_SPEED*speed+1e-8)
            tick, = path.crossings
            self.assertGreater(np.linalg.norm(v[tick,:3]),.01)
            self.assertLess(np.linalg.norm(path.at(tick)[:3]-via[:3]),.0041)

    def test_turn_and_budget_rejected_before_actuation(self):
        from simpleharness.trajectory import track
        from test_trajectory import Driver
        for goal, horizon in [([0,0,0],150),([.2,0,0],3)]:
            driver = Driver()
            with self.assertRaises(ValueError):
                track(driver, goal, max_steps=horizon, via=[(.09,0,0)])
            self.assertEqual(driver.log, [])

    def test_slip_and_stall_stop_before_following_waypoint(self):
        from simpleharness.trajectory import track
        from test_trajectory import Driver
        class Slip(Driver):
            def _step_env(self, action):
                super()._step_env(action)
                self._last_obs_gripper = 0.
        for driver, reason in [(Slip(),"grip_changed"), (Driver(True),"stalled")]:
            result, info = track(driver, [.28,0,0], max_steps=150, via=[(.16,0,0)],gripper=1)
            self.assertEqual(info["status"], reason)
            self.assertLess(result["steps_used"], info["planned_steps"])
            self.assertFalse(info["crossings"])
