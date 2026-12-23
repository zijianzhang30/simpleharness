"""Optional XY-only experiment on a dedicated LIBERO-PRO host. No policy-side estimator."""

import json
import math
import time

from simpleharness.adapters.libero.libero_rgb import prompt, toolkit_for

STARTS = {3: (-.095, -.070), 7: (-.065, .043), 12: (.015, -.062),
          16: (.003, .028), 28: (-.107, -.008), 33: (-.027, -.098)}
Z, TOL, STEPS = 1.175, .002, 80
CONDITIONS = {
    "A": "Direct control. Judge each move direction and distance yourself from the current RGB and robot "
         "state. Observe and refine as needed. Do not deliberately probe or fit a numerical motion-to-image mapping.",
    "B": "Interactive control. Begin with two small independent XY probe motions of about 10 mm each. "
         "Use the observed changes of the same landmark and measured robot displacements to compute a local "
         "relationship yourself in Python for correction. Do not apply an unreliable estimate.",
}


def planar_guide(turns, seconds):
    task = ("Center the red-ringed white plate in the wrist image. Align the center of its circular rings to pixel "
            "(column 128, row 128), zero-based, right and down positive. Minimize final Euclidean pixel error. "
            "Finish when visually within 5 pixels. Do not grasp. No automatic success signal.")
    common = prompt(task, steps=STEPS, turns=turns, seconds=seconds, position_tol=TOL)
    common = common.replace("The initial image is high resolution. Subsequent frames use a 256x256 raster.",
                            "All images use a 256x256 raster. The supplied initial wrist image is saved as frame 0.")
    motion = """robo.move(delta=[dx,dy,0]) or robo.move(pose=[x,y,1.175]) uses metres in the world XY plane. The host holds z=1.175, pitch=yaw=0 and keeps the gripper open. No gripper commands allowed. Check actual motion. Position tolerance is 0.002 m. XY travel <=0.100 m per move. Bounds x [-0.22,0.12], y [-0.19,0.16].
Each move automatically saves before and after frames. The return value has before, after, steps, actual_delta (world xyz), actual_rotation (xyzw), status, reached and error_m. Print or return data explicitly. All moves including probes count. Several calls can share one Cell.
"""
    return common[:common.index("robo.move(")] + motion + common[common.index("memory.read("):]


def planar_prompt(mode, turns, seconds):
    return planar_guide(turns, seconds) + "\n" + CONDITIONS[mode] + "\n"


def restrict_xy(api, remaining):
    move = api.move

    def xy_only(pose=None, *, delta=None):
        if (pose is None) == (delta is None):
            raise ValueError("one pose or delta required")
        u = list(map(float, delta if delta is not None else pose))
        if len(u) != 3 or not all(map(math.isfinite, u)):
            raise ValueError("expected 3 finite coordinates")
        now = api.state().eef_pos
        if delta is not None:
            if abs(u[2]) > 1e-7:
                raise ValueError("only XY motion")
            x, y = now[0] + u[0], now[1] + u[1]
        else:
            if abs(u[2] - Z) > .004:
                raise ValueError("fixed height")
            x, y = u[:2]
        if math.dist([x, y], now[:2]) > .10000001 or not (-.22 <= x <= .12 and -.19 <= y <= .16):
            raise ValueError("out of planar bounds")
        if remaining() <= 0:
            raise ValueError("control budget exhausted")
        return move(pose=[x, y, Z, 0., 0.])

    def disabled(*args, **kwargs):
        raise ValueError("no gripper actions for planar alignment")

    api.move, api.gripper = xy_only, disabled


def install_planar(play, tools, joints, output, seed, mode, turns, seconds):
    """Use a fixed setup pose before starting the shared 80-step policy allowance."""
    base = toolkit_for(play.ArmToolkit, output / "events.jsonl", joint_positions=joints, memory_mode="M3",
                       libero_tools=tools, position_tol=TOL)

    class Planar(base):
        def __init__(self, robot, **kwargs):
            native = robot.move_pose
            start = native(xyz=[*STARTS[seed], Z], target_pitch=0., target_yaw=0., gripper=-1.,
                           tol=TOL, max_steps=85)
            if not 0 <= start.final_dist_m <= .005:
                raise RuntimeError("setup position error")
            state = robot.state()
            used = robot._backend.env_steps()
            setup = dict(steps=used, step=state.step, xyz=state.eef_pos, quat=state.eef_quat,
                         dist=start.final_dist_m)
            (output / "setup.json").write_text(json.dumps(setup, allow_nan=False))

            def remaining():
                return STEPS - (robot._backend.env_steps() - used)

            def capped(**kw):
                left = remaining()
                if left <= 0:
                    raise ValueError("control budget exhausted")
                return native(**kw, max_steps=min(left, 40))

            robot.move_pose = capped
            super().__init__(robot, **kwargs)
            api = self._globals["robo"]
            restrict_xy(api, remaining)
            frame = api.observe()
            if frame.id != 0 or frame.state.step != state.step:
                raise RuntimeError("initial wrist mismatch")
            image = output / "wrist.png" / f"{state.step:02}.png"
            (output / "initial.png").write_bytes(image.read_bytes())
            self.remaining = remaining

        def execute_tool(self, name, input_dict):
            start = time.perf_counter()
            result = super().execute_tool(name, input_dict)
            elapsed = time.perf_counter() - start
            rec = dict(name=name, elapsed=elapsed, images=len(result.images), ticks=STEPS - self.remaining())
            with (output / "timing.jsonl").open("a") as stream:
                stream.write(json.dumps(rec) + "\n")
            return result

        def get_tools_spec(self):
            specs = super().get_tools_spec()
            for spec in specs:
                if spec["name"] == "finish":
                    spec["description"] = ("Finish when centered, unable to improve or at the budget. "
                                           "This visual alignment task has no native termination signal.")
            return specs

    def build_prompt(arm, card, **kwargs):
        card.images.clear()
        card.images["wrist"] = str(output / "initial.png")
        return planar_prompt(mode, turns, seconds)

    play.ArmToolkit = Planar
    if mode != "C":
        play.build_prompt = build_prompt
