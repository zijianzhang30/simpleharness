"""Server entry for one matched LIBERO-PRO Cell episode. Defaults to setup verification."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys


REPO = Path(__file__).resolve().parents[1]
LAB = REPO.parent / "libero-cross-task-scaling-20261204"
RUN = LAB / "simpleharness-sol62-6dof-validation38-x6dsbced"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(name):
    """Read the frozen experiment inputs only. Never import its policy."""
    manifest = json.loads((RUN / "freeze.json").read_bytes())
    for key in ("plan.json", "cameras.json", "mount.json"):
        if digest(RUN / key) != manifest[key]:
            raise ValueError(f"changed reference input: {key}")
    plan = json.loads((RUN / "plan.json").read_bytes())
    case = json.loads((REPO.parent / "cases.json").read_bytes())[name]
    matches = [t for t in plan["tasks"] if t["task"] == case["task"]]
    if len(matches) != 1:
        raise ValueError(f"expected one reference task for {name}")
    task = case
    assert task["camera_key"] == matches[0]["camera_key"]
    bank = json.loads((RUN / "cameras.json").read_bytes())
    rig = bank[task["camera_key"]]
    if plan["skill"] or plan["reasoning_effort"] != "high" or plan["service_tier"] != "default":
        raise ValueError("unexpected reference policy")
    protocol = json.loads((REPO.parent / "plan.json").read_bytes())
    assert protocol["model"] == "gpt-6-astra" and protocol["reply_limit"] == 40
    plan.update(model=protocol["model"],live_turn_limit=protocol["reply_limit"])
    return plan, task, rig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", help="reference variant, e.g. libero_10_swap_t5")
    parser.add_argument("output", type=Path, help="new episode directory")
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--live", action="store_true", help="run the model instead of the setup check")
    args = parser.parse_args()
    out = args.output.resolve()
    if out.exists() or RUN in out.parents:
        parser.error("use a fresh path outside the frozen run")
    plan, task, rig = prepare(args.task)
    study = LAB / "libero90-long-eval-20261212"
    sys.path[:0] = [str(REPO), str(LAB), str(study)]
    import baseline
    env_paths = [str(p) for p in baseline.PYPATH]
    sys.path[3:3] = env_paths
    os.environ.update(
        PYTHONPATH=os.pathsep.join([str(REPO), str(LAB), str(study), *env_paths]),
        RPENT_ROOT=str(baseline.BRIDGE / "rpent"), LIBERO_TYPE="pro",
        LIBERO_CONFIG_PATH=str(LAB / "config/benchmark"), MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl",
        HF_HUB_OFFLINE="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
        TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="1", PYTHONDONTWRITEBYTECODE="1",
        PILOT_SETTLE_STEPS=str(plan["settle"]), PILOT_RESET_RECEIPT=str(out / "settled-state.json"))
    from simpleharness.geometry import Camera
    from tools import run_rgb

    def check_start(card):
        actual = digest(out / "settled-state.json")
        prior = task["prior_state_hash"]
        if (card.task_language.strip().lower() != task["instruction"].strip().lower()
                or (prior is not None and actual != prior)):
            raise ValueError("task or settled state differs from reference")
        record = dict(key=args.task, task=task["task"], seed=task["seed"], camera_key=task["camera_key"],
                      mode="paired-cells", model=plan["model"], effort="high", skill=False,
                      control_steps=task["control"], python_calls=plan["live_turn_limit"],
                      reference=RUN.name, settled_sha256=actual, same_initial_state=(True if prior else None), live=args.live)
        (out / "comparison.json").write_text(json.dumps(record, indent=2) + "\n")

    options = [str(out), "--paired-cells", "--suite", task["suite"], "--task", str(task["index"]),
               "--seed", str(task["seed"]), "--cuda-device", str(args.gpu), "--model", plan["model"],
               "--max-episode-steps", str(task["control"] + plan["settle"]),
               "--reset-steps-used", str(plan["settle"]), "--seconds", str(plan["seconds"]),
               "--turns", str(plan["live_turn_limit"]), "--rpent-root", os.environ["RPENT_ROOT"],
               "--wrist-mount", str(RUN / "mount.json"), "--wrist-rig", "libero-panda"]
    home = None
    if args.live:
        if digest(RUN / "guard.py") != json.loads((RUN / "freeze.json").read_bytes())["guard.py"]:
            raise ValueError("reference profile guard changed")
        from importlib.util import module_from_spec, spec_from_file_location
        spec = spec_from_file_location("profile_guard", RUN / "guard.py")
        guard = module_from_spec(spec)
        spec.loader.exec_module(guard)
        home = str(guard.checked_profile())
    else:
        options.append("--boot-only")
    free = {d["index"] for d in baseline.device_inventory() if d["free_mib"] >= 8500
            and d["utilization_percent"] <= 85 and d["mig"] == "Disabled"}
    if args.gpu not in free:
        parser.error("requested GPU unavailable")
    with (LAB / "config" / f"gpu{args.gpu}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_rgb.main(options, fixed_camera=Camera(rig["K"], rig["pose"], 256, 256),
                     check_start=check_start, env_entry=Path(__file__).resolve(),
                     codex_bin=str(baseline.CODEX), codex_home=home)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--rgbd-server"]:
        sys.argv.pop(1)
        from pyrua_env import env_server  # same settling protocol as the reference
        from simpleharness.libero_rgb import configure_depth
        configure_depth(env_server, True)
        env_server.main()
    else:
        main()
