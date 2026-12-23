# SimpleHarness streaming execution for LIBERO-PRO

The server development checkout is separate from the original 40-episode archive.
Use `tools/run_rgb.py` with the usual H2 episode and camera options plus `--duplex`.
This opt-in mode selects paired RGB, M3 trajectory control, transition checks, M1
history and stall review. Depth and the two calibration profiles remain optional.
The default planning client uses the configured Codex app-server with high
reasoning effort. A live run consumes model quota. The offline checks below do not.

## Execution

* `simpleharness/core/codex_stream.py` receives deltas from one ephemeral planner session.
* `simpleharness/core/duplex.py` validates complete numbered JSON lines. It commits
  one action at a time. An already committed action can finish if a later line
  fails. Invalid or truncated tails cannot issue any more motion.
* `simpleharness/core/phases.py` owns ordered execution. A failed motion, uncertain
  grasp, possible slip, episode end or exhausted budget cancels dependent actions.
* `simpleharness/manipulation/trajectory.py` blends explicit free-space waypoints. H2 checks IK
  before moving and logs the measured displacement error and speed at each crossing.
  Reachability checks do not guarantee collision-free travel.
* `tools/duplex_libero.py` snapshots observations and state on the simulator thread.
  A standalone complete Python Cell is routed through the H2 Cell host. A partial
  program is never evaluated.

## Example format

```jsonl
[0,["pose",[0.10,0.05,1.20],0.7]]
[1,["fly",[[0.14,0.05,1.20],[0.18,0.06,1.20]],0.7]]
```

Coordinates illustrate the format only. Each reply starts at index zero.
A complete newline-terminated row may dispatch before the next row arrives.
A final row without a newline requires successful completion of the turn.
The last `fly` explicitly authorizes an unobstructed path with an unchanged
gripper. Each pose contains world XYZ metres and optionally pitch and yaw or
[full orientation](six-dof.md). Keep the pose dimension consistent in a flight.
Use separate motions for contact, sharp turns or uncertain clearance.
The ordinary `pose` and `delta` rows stop at the requested endpoint.

One future draft can be requested during a final free flight. It sees the
pre-flight snapshot and the conditional end pose. Only a single absolute
`fly` or `wait` is allowed. The draft is held until the current motion has
finished, the model has completed the draft, and measured pose, grip, state
and control tick accounting agree. No recursive speculative chain is started
from a draft. A failed check drops the draft. The next fresh request sees the
actual outcome. The host logs planner, dispatch and handoff events in
`events.jsonl`. Use `--no-stream` or `--no-prefetch` to isolate the mechanisms.

## Verification

Run `python -m unittest discover -s tests` in this directory.
In the separate development directory on the experiment server, `python tools/check_libero_duplex.py`
uses the pinned LIBERO-PRO host, archived reset state and one free GPU. It
runs a five-waypoint control comparison in separate output directories.
Only the timing and contents of the planner's action stream are scripted.
The arm is simulated in LIBERO-PRO. The check includes timing synchronization
to exercise overlap, so its wall time is unsuitable for estimating model
latency. It measures neither task success nor real robot performance.
