"""Fixed agentview calibration. CLI only replays data. Sampling is LIBERO-only."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from simpleharness.perception.self_calibration import calibrate, gripper_landmark


def sample_libero(robo, pose):
    """One empty-Panda sample in an isolated LIBERO calibration episode.

    The host supplies a clear path. Use M3 trajectory motion, monitored
    gripper and dual RGB. Segment gating must be off for empty grasp tests.
    No retries or recovery actions after unexpected feedback.
    """
    def check(t):
        if (t.terminated or t.truncated or t.error or t.blocked or t.after is None
                or t.control_steps_left == 0):
            raise RuntimeError(f"calibration stopped: {t.status}")

    def grip(command):
        t = robo.gripper(command)
        check(t)
        if (t.status != "commanded" or not t.settled or t.opening_m is None
                or (command == -1 and not .070 <= t.opening_m <= .085)
                or (command == 1 and not 0 <= t.opening_m <= .006)):
            raise RuntimeError("unexpected contact or unsettled gripper")

    state = robo.state()
    if state.terminated or state.truncated or not .070 <= state.gripper_opening <= .085:
        raise RuntimeError("start with an open, empty simulated Panda")
    move = robo.move(pose=pose, speed=.65)
    check(move)
    if move.status != "reached" or not move.reached:
        raise RuntimeError(f"waypoint not reached: {move.status}")
    # Each monitored open command advances simulation while the arm settles.
    for _ in range(6):
        grip(-1)
    opened = robo.observe("agentview")
    grip(1)
    closed = robo.observe("agentview")
    grip(-1)
    return opened, closed


def calibrate_libero(robo, fit_poses, check_poses, *, cache, rig, intrinsics=None):
    """Host-side setup in a dedicated empty-gripper simulation episode.

    The cache is checked with new observations on every startup. Plan clear
    routes for a cold start (fit then check) and a stale cache (check then fit).
    """
    if not isinstance(rig, str) or not rig.strip():
        raise ValueError("a rig identifier is required")
    fit_poses, check_poses = list(fit_poses), list(check_poses)
    if len(fit_poses) < 10 or len(check_poses) < 4:
        raise ValueError("insufficient calibration waypoints")

    def landmarks(poses):
        for pose in poses:
            yield gripper_landmark(*sample_libero(robo, pose))

    training = landmarks(fit_poses)
    if not Path(cache).exists():
        training = list(training)
    return calibrate(training, landmarks(check_poses), cache=cache, rig=rig, intrinsics=intrinsics)


def replay(folder):
    """Read paired agentview frames. No calibration metadata is consumed."""
    rows = json.loads((folder / "states_calib.json").read_bytes())
    with np.load(folder / "rgb.npz", allow_pickle=False) as archive:
        frames = archive["rgb"]
    if frames.ndim != 5 or frames.shape[:2] != (len(rows), 2):
        raise ValueError("expected one open/closed pair per state record")
    train, checks = [], []
    for row, pair in zip(rows, frames):
        if type(row["train"]) is not bool:
            raise ValueError("need an explicit train/check split")
        opened, closed = (SimpleNamespace(camera="agentview", rgb=image,
                                          state=SimpleNamespace(**row[phase]))
                          for phase, image in zip(("before", "after"), pair))
        (train if row["train"] else checks).append(gripper_landmark(opened, closed))
    return train, checks


def from_capture(folder, *, intrinsics_path=None, checks_folder=None, cache=None, rig=None):
    """Rebuild a camera from raw pairs. Never read renderer extrinsics."""
    k = None if intrinsics_path is None else json.loads(intrinsics_path.read_bytes())
    train, checks = replay(folder)
    if checks_folder is not None:
        _, checks = replay(checks_folder)
    return calibrate(train, checks, intrinsics=k, cache=cache, rig=rig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--cache", type=Path, help="optional JSON output or prior camera to verify")
    p.add_argument("--rig", help="unique camera/robot setup identifier for this cache")
    p.add_argument("--intrinsics", type=Path, help="rectified RGB 3x3 matrix as a JSON array")
    p.add_argument("--checks", type=Path, help="separate capture with fresh check observations")
    args = p.parse_args()
    if args.cache and not args.rig:
        p.error("--cache requires --rig")
    result = from_capture(args.folder, intrinsics_path=args.intrinsics, checks_folder=args.checks,
                          cache=args.cache, rig=args.rig)
    print(json.dumps(dict(
        reused=result.reused, fit_count=result.fit_count, check_count=len(result.check_errors_px),
        median_px=float(np.median(result.check_errors_px)), max_px=max(result.check_errors_px),
        intrinsics=result.camera.intrinsics.tolist(), camera_to_world=result.camera.camera_to_world.tolist()
    ), indent=2))


if __name__ == "__main__":
    main()
