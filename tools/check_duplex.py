"""Offline free-flight check with the robosuite Panda MJCF, MuJoCo and H2 Cells.

The local operational-space test driver uses no task objects or camera rendering.
Only the numerical state, timing, Cell bridge and motion path are under test.
"""
import argparse
import json
from math import dist
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic
from types import SimpleNamespace as NS
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from pyrualean._backend import Ledger
from pyrualean.arms import ArmToolkit

from simpleharness.adapters.libero.libero_rgb import toolkit_for
from simpleharness.manipulation.trajectory import DT, KP, _pose
from tools.duplex_libero import run_policy


class PandaDriver:
    _recording = True
    _last_obs_gripper = .08

    def __init__(self, model):
        self.m = model
        self.d = mj.MjData(model)
        self.d.qpos[:] = [0, -.161037389, 0, -2.44459747, 0, 2.2267522, .78539816]
        mj.mj_forward(model, self.d)
        self.body = model.body("right_hand").id
        self.ticks = []
        self.env = NS(raw_obs=self.observe, terminated=False, truncated=False)
        self._backend = NS(env_steps=self.recorded_frame_count)
        self._ledger = Ledger()
        self.started = Event()
        self.orientation = self.d.xmat[self.body].reshape(3, 3).copy()

    def _reported_success(self):
        return False

    def _take_show_requests(self):
        return []

    def recorded_frame_count(self):
        return len(self.ticks)

    def position(self):
        return self.d.xpos[self.body] + .097*self.d.xmat[self.body].reshape(3, 3)[:, 2]

    def observe(self):
        return dict(robot0_eef_pos=self.position(), robot0_eef_quat=np.roll(self.d.xquat[self.body], -1))

    def state(self):
        angles = _pose(self.observe())[3:]
        return NS(step=len(self.ticks), eef_pos=self.position(), eef_quat=np.roll(self.d.xquat[self.body], -1),
                  eef_pitch=angles[0], eef_yaw=angles[1], gripper_qpos=(.04, -.04),
                  gripper_opening=.08, terminated=False, truncated=False)

    def image(self, *args, **kwargs):
        return np.zeros((32, 32, 3), dtype=np.uint8)

    def move_pose(self, **kw):
        raise AssertionError("trajectory monitor missing")

    def set_gripper(self, **kw):
        raise AssertionError("free flight must never touch the gripper")

    def _step_env(self, action):
        m, d = self.m, self.d
        target = self.position() + .05*action[:3]
        jac = np.empty((6, 7))
        mass = np.empty((7, 7))
        for _ in range(round(DT/m.opt.timestep)):
            pos = self.position()
            mj.mj_jac(m, d, jac[:3], jac[3:], pos, self.body)
            mat = d.xmat[self.body].reshape(3, 3)
            angular = .5*np.cross(mat.T, self.orientation.T).sum(axis=0)
            err = np.r_[target-pos, angular]
            accel = KP*err - 2*np.sqrt(KP)*jac@d.qvel
            mj.mj_fullM(m, mass, d.qM)
            cmd = mass@np.linalg.pinv(jac)@accel + d.qfrc_bias
            d.ctrl[:] = np.clip(cmd, *m.actuator_ctrlrange.T)
            mj.mj_step(m, d)
        self.ticks.append((monotonic(), self.position()))


def run(model, folder, continuous):
    class Driver(PandaDriver):
        pass

    robot = Driver(model)
    log = folder / "events.jsonl"
    host = toolkit_for(ArmToolkit, log, joint_positions=lambda _: tuple(robot.d.qpos),
                       libero_tools=NS(LiberoPrimitives=Driver), segment_cells=True,
                       dual_rgb=True, memory_mode="M3", trajectory_motion=True,
                       adaptive_motion=True, motion_diagnostics=True, control_budget=150)
    kit = host(robot, arm="cells", workspace=folder, max_turns=8, images="none", feedback="pure")
    origin = robot.position()
    points = [(origin + np.array(v)).tolist() for v in [
        [.035, 0, -.01], [.08, -.005, -.02], [.125, -.018, -.03],
        [.17, -.032, -.04], [.205, -.04, -.055]]]
    clocks = {}
    active = Event()

    def row(i, op):
        return json.dumps([i, op]) + "\n"

    def planner(snapshot, cancel, deadline):
        state, images = snapshot
        assert len(images) >= 2 and images[0].startswith(b"\x89PNG")
        snap = json.loads(state)
        if snap["mode"] == "IN_FLIGHT":
            clocks["draft_start"] = monotonic()
            assert active.wait(2)
            yield row(0, ["fly", [points[-1]]])
            clocks["draft_end"] = monotonic()
        elif not snap["state"]["step"]:
            if continuous:
                yield row(0, ["pose", points[0]])
                assert robot.started.wait(2)
                clocks["second_row"] = monotonic()
                yield row(1, ["fly", points[1:4]])
            else:
                yield "".join(row(i, ["pose", p]) for i, p in enumerate(points))
        elif snap["last_status"] == "cell":
            assert "cell_ok" in snap["cell"]["result"]
            yield row(0, ["finish"])
        else:
            yield row(0, ["cell", "print('cell_ok', robo.state().step)"])

    original = robot._step_env

    def tick(action):
        original(action)
        clocks.setdefault("first_tick", monotonic())
        robot.started.set()
        if "draft_start" in clocks:
            active.set()

    robot._step_env = tick
    result = run_policy(kit, planner, turns=8, seconds=20, prefetch=continuous)
    events = [json.loads(line) for line in log.read_text().splitlines()]
    actions = [e for e in events if e["event"] == "transition"]
    marks = [x for e in events if e["event"] == "progress" for x in e.get("crossings", [])]
    flights = [e for e in events if e["event"] == "dispatch" and e["action"] == "fly"]
    result.update(status=[e["status"] for e in actions],
                  final_error_mm=round(dist(robot.position(), points[-1])*1000, 3),
                  crossing_mm=[round(x[1]*1000, 3) for x in marks],
                  crossing_m_s=[round(x[3], 4) for x in marks])
    if continuous:
        result.update(early=clocks.get("first_tick", float("inf")) < clocks.get("second_row", 0),
                      draft_overlap=bool(flights and "draft_end" in clocks and
                                         flights[0]["start"] < clocks["draft_end"] and
                                         clocks["draft_start"] < flights[0]["end"]))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panda_xml")
    args = parser.parse_args()
    # The robosuite robot is normally included in a radian-based arena.
    xml = Path(args.panda_xml).resolve()
    root = ET.parse(xml).getroot()
    compiler = root.find("compiler")
    if compiler is None:
        compiler = ET.SubElement(root, "compiler")
    compiler.attrib.update(angle="radian", assetdir=str(xml.parent))
    model = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    with TemporaryDirectory() as folder:
        a = run(model, Path(folder)/"separate", False)
        b = run(model, Path(folder)/"duplex", True)
    print(json.dumps(dict(driver="MuJoCo Panda (local test servo)", planner="scripted, no model",
                          separate=a, duplex=b), indent=2))
    assert a["status"] == ["reached"]*5 and b["status"] == ["reached"]*3
    assert b["early"] and b["draft_overlap"] and b["steps"] < a["steps"]
    assert len(b["crossing_m_s"]) == 2 and min(b["crossing_m_s"]) > 0
    assert max(a["final_error_mm"], b["final_error_mm"], *b["crossing_mm"]) <= 12


if __name__ == "__main__":
    main()
