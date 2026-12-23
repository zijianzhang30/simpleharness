# Running SimpleHarness on the December LLM4Robot-Bench layouts

For L3-02 comparisons, follow the [shared nut protocol](llm4robot-nut.md).
The development default uses 1.5 mm engagement, `studmax` and 120 motion decisions.
Report the original release separately.

## Task skills in the five bimanual comparisons

The 2026-12-20 comparison covers L1-04, L2-01, L2-02, L3-02 and L3-03.
Each method has five slots per task. A task skill means guidance from earlier
attempts, such as a task note, a saved program or a learned operator.

| Method | Task skills | Evidence |
|---|---|---|
| SimpleHarness | Off | Use the general harness without an external task skill or fixed program. |
| PyRUA-Lean | Off | Leave `PYRUALEAN_SKILL_FILE` unset and check that the episode has no `stage2_skill`. |
| HexaShell | Off | Leave `EVOHARNESS_HEXA_TASK_SKILL` and `R5_CONTINUAL_OPERATOR` unset. Check that both `card.skill` and `settings.skills` are false in the HexaShell result. |
| ASPIRE System 2 | CaP experience allowed | Count archived CaP observations in the prompt as a skill. Record tool-only runs and unverified historical prompts separately. |

The ASPIRE adapter supplies fixed CaP observations for the nut and stacked
books. It does not update a skill library between trials. In the local
workspace, use `runs/hexashell-noskill-20261220/comparison.md` for the
post-hoc rotation and detachment endpoint on L3-02. The adjacent `report.md`
and `slots.csv` keep the native outcomes. The earlier bimanual table includes
16 HexaShell runs with task notes. The revised table excludes those runs
and uses the shared 1.5 mm nut cohort. Reused trials have different budgets
and initial conditions, recorded per trial where known.

This adapter uses a model client and a simulation host. The host runs Isaac Sim,
the R5 controller and the native task evaluator. The client uses the existing
SimpleHarness CodexPlanner and an isolated experiment profile. Model credentials
stay on the client. The adapter does not require changes to PhysLadder or the
historical runs.

## Experiment

The eight tasks come from the first development round of
`llm4robot-continual-20261206`. Each starts at seed 73000. The stored manifest
and original episode inputs supply the reset. The wrapper verifies the asset,
configuration and pose hashes before starting Isaac. It resolves L1-03 and
L3-04 to their recorded variant configurations. The bottle reset applies the
registered translation to the repaired assembly. The drawer task is L2-05.

Each task has a fresh GPT-6.2-Sol High session, no task skills, 40 model turns,
60 native motion decisions and a 900-second policy budget, including the
worker startup and network round trips. The timer stops accepting commands
at the deadline. A native motion already dispatched can finish after the deadline.
Only the simulator scores. A wrapper error without an evaluated outcome is
recorded separately. Keep all policy failures. Use new run IDs for retries
after infrastructure errors.

## Host

Use the existing R5 environment. The project directory must be a sibling of
the December campaign, EvoHarness, PhysLadder and the installed runtimes.
The launcher takes a task, unique run ID and physical GPU number. The following
command checks the native observation, depth and motion interfaces without
calling a model.

```sh
bash tools/llm4robot/launch.sh L2-02 check01 0 --smoke
```

The live adapter uses a disposable, unprivileged Docker worker with no
network and a read-only root filesystem. Only the Cell code executes in this
worker. It receives the SimpleHarness camera and height map modules and accesses
the robot through an allowlisted RPC interface. Each observation includes
the current overview and both wrist views, measured state and five recent
transitions. Cell queries use the original RGB-D resolution. The adapter
uses the native R5 planner, arm names and WXYZ poses. The synchronized
command is available for L3-03. A move's `ok` flag means measured arrival.
A gripper command alone cannot establish that an object is held.

## Client

Use the local checkout beside the existing LIBERO experiment environment.
The client at `runs/llm4robot8-20261218/client.py` reuses the experiment
profile guard and pinned executable. Create a local
`runs/llm4robot8-20261218/host.local.json` with the SSH target and remote
checkout path. For example, use
`{"host":"user@simulation-host","port":22,"base":"/srv/simpleharness"}`.
Set `R5_KNOWN_HOSTS` to a trusted OpenSSH hosts file for that server.
Check both GPU queues are idle before starting. Use only the desired task IDs.

```sh
cd runs/llm4robot8-20261218
python -u batch.py fresh01 L2-02 L2-05 L3-03 L3-04 L2-01 L1-03 L3-02 L3-01
python progress.py
```

Use `R5_GPU=1` for a single serial queue on GPU 1. Each SSH session carries
observations and Cell replies. Keep the client running until the simulator
has written its result. The remote launcher redirects native stdout to
`logs/eval`. A separate descriptor carries the policy messages.

## Evidence

The client saves `turns.jsonl` and the policy prompt in each attempt directory.
On the server, `runs/eval/<task>_<run-id>/` contains the original frames,
actions, result and assessment. Use `cells.jsonl` and `workspace/cell_*.py`
for the adapter's actual Cell history. The native host's own Python tool count
does not include the external worker. Run the following from the host project
root to audit the historical scores and the new valid attempts. The audit
assumes one evaluated attempt per task for this experiment.

```sh
python runs/llm4robot8-20261218/audit.py
```

## Original 16-task suite

The December archive covers eight development layouts. Use the separate
`original16` mode for one pass over all 16 original task IDs installed on
the host, excluding the 16 alternative settings. The original suite uses
seed 0 and checks the release catalogue's instruction, config path and wall
limit for each task. It bypasses December layout restoration, the historical
marker overlay and development gravity, contact and nut reset changes. The
host launcher verifies its upstream version before replacing its historical
task selection for this invocation. The shared upstream installation stays
unchanged.

From the repository root, with `R5_KNOWN_HOSTS` set, run a fresh tag once
the two targeted development runs have passed.

```sh
R5_SUITE=original16 R5_DEV_SEED=0 R5_STAGE=I R5_GOAL_CHECK=1 \
  R5_POLICY_SECONDS=4800 R5_CONTACT_PROFILE=stock R5_NUT_START=original \
  python -Bu runs/llm4robot8-20261218/batch.py original16-run01
```

An explicit list after the tag selects a subset. With no GPU override,
even and odd list positions go to separate serial queues. This is an
internal evaluation using 40 Cells by default and 60 native motion decisions.
For extended development trials, set `R5_POLICY_TURNS=80` on the client.
The client and host check the remaining turns each round. The retry campaign
restores the default turn limit for the original suite. Report both budgets
alongside scores.
Each task receives a fresh model session. The optional client setting
`R5_GOAL_CHECK=1` repeats the original instruction and a common progress
reminder on each turn. The reminder is recorded in `settings.json`.
`turns.jsonl` preserves raw server observations. No scorer data enters
the model input. The eight-task historical audit above does not apply to
the 16-task suite.

## Reproducing the precision experiment

The L2-01 launcher uses the historical marker overlay. On a newly prepared
server run `python tools/llm4robot/prepare_marker.py` from the checkout
first. This creates a local copy under `deps/marker` and verifies the files
against the historical source manifest. The shared installation stays intact.

The default run has no task guidance. To request the experimental precision
profile, set the environment on the client. The batch launcher propagates
the flag over SSH. Use a fresh tag for each experiment.

```sh
cd runs/llm4robot8-20261218
R5_CONTACT=1 python -u batch.py fresh-contact L3-02 L3-03
```

This profile adds the NumPy-only `r5_contact` module inside the worker, keeps
the planner's failure message in recent feedback and supplies a short strategy
paragraph for each of these two tasks. It loads no skill library or recorded
poses. Its scores measure the combination of tools and prompting. The pose
preview uses the measured TCP and joints, the R5a arm dimensions and a
symmetric 2.5-radian joint bound. It may miss singular branches. A candidate
can still fail collision checks or trajectory planning. Native planning remains
authoritative. The pair operation checks the two endpoints before sending
one synchronized motion. No native action is sent on a preview failure.

For this particular experiment, `source.sha256` plus the changed marker
launcher in `marker.sha256` describe the baseline. Earlier versions of changed
files live in the run's `frozen/` tree. The second profile is recorded in
`contact.sha256`. Call `audit.py` on the original host after all ten valid
runs have finished. Its selection is pinned to sol01–03 and contact01.
The two zero-motion infrastructure errors are kept separately. The command
below also reconstructs approximate per-action timing from the original
host file timestamps. Copying files without preserving timestamps invalidates
the calculation.

```sh
cd runs/llm4robot8-20261218
python audit.py > audit.json
python contact_audit.py > stages.json
python timing.py r5 > timing.json
python trace.py > trace.json
OPENBLAS_NUM_THREADS=1 python book_replay.py > visibility.json
```

On the client use `python timing.py libero > libero-timing.json` and, after
retrieving the host summaries, `python inspect_runs.py`. The latter creates
a self-contained HTML comparison with expandable action details. The depth
replay estimates visible area from historical images. This diagnostic was
developed after contact01 and was absent from both live profiles.

## Joint planning and contact feedback

The December client defaults to development seed 73000. `R5_DEV_SEED`
selects an archived development reset in 73000–73004. The seed identifies
the reset. It does not make model output deterministic. The same task,
model, camera inputs, budget and version must be used for a paired comparison.

With `R5_PRECISION=1` the client selects the saved overview fit at
`runs/r5-precision-20261218/overview_v2.json` on the host. This includes
the contact profile, task hints and a literal top-level `# END_CELL`
delimiter. The fit applies to the fixed camera in the calibrated setup.
Wrist camera poses still come from the simulator. Regenerate the calibration
after hardware changes.

- `robo.shaft_grasps` fits a cylinder to a user-selected patch and rough axis.
  `robo.presentations` plans the holding wrist and the opposite approach,
  contact and turn together. `robo.reanchor` updates the plan from the measured
  holding wrist. All three require a new object measurement after slip.
- `robo.push_options` previews paired poses for approach, descent, contact,
  push and exit. Use `robo.layers` to check for changes in exposed lower
  area. Neither the layer estimate nor the top rectangle measures the
  benchmark's common turn angle. Only L3-03 permits synchronized moves.
- The optional `R5_GRIP=1` adds feedback on both hands after each motion.
  A full close tracks the observed normalized gap. A gap at most 0.025 is
  near closed. A completed close at 0.05 or above starts tracking. A change
  of over 40% raises a warning. Nonzero gripper targets reset the relevant
  reference when accepted. These are development heuristics in simulation.
  All planner commands remain under the policy's control.

For a test lift, save the public state and a visible Nx3 object patch away
from fingers, fixtures and the table. After a successful short motion, call
`robo.follow(patch, before, robo.observe(), t, arm='right')` with that
motion's return value. The helper compares the fresh depth image to two
projections of the patch, stationary and rigidly carried. Occluded or invalid
pixels cannot disprove a pose. If both hypotheses fail, a small search about
the finger axis can flag a possible pivot. A reported pivot angle is a
diagnostic hypothesis. Re-measure the object before planning further.
The helper never moves the robot and never reads the evaluator.

Run the isolated checks on the host. The GPU check uses a fresh ID and
two fixed gripper commands in simulation. No model is called.

```sh
cd runs/r5-board-20261218
/root/miniconda3/bin/python -B worker_check.py
/root/miniconda3/bin/python -B gpu_check.py grip-next 1
```

To run the experimental profile on the configured client, first set
`R5_KNOWN_HOSTS` as described above. Use a fresh tag per variant and seed.

```sh
cd runs/llm4robot8-20261218
R5_PRECISION=1 R5_GRIP=1 R5_DEV_SEED=73001 python -u batch.py feedback-next L3-02 L3-03
```

The precision01–03 trials predate the grip monitor. See
[the development comparison](../runs/r5-board-20261218/report.md) for
specific revisions, receipts and limitations.

## Zero-shot development profile

On the client, set the existing trusted host file and use an unused run ID.

```sh
cd runs/llm4robot8-20261218
R5_ZERO_SHOT=1 R5_GPU=0 R5_DEV_SEED=73001 python -u batch.py fresh-zero L3-02
```

The batch wrapper enables the geometry and contact APIs, fitted overview and
grip feedback. It removes the task-dependent strategy paragraphs. The general
tool reference stays identical across tasks. The first observation still
contains the benchmark's task instruction. No demonstration, prior episode,
program or skill file is supplied. These are development resets. The helper
implementations and their parameters have been informed by earlier R5 work.

- `robo.route(arm, poses)` checks pose endpoints and sums the largest joint
  change on each leg. Distances are radians on the selected IK branches.
  This is a ranking proxy. It cannot certify paths or predict completion time.
- `robo.axial(arm,center,axis,closing,deg=15.,rise=0.,clearance=.04,recess=.012,symmetry=2)`
  compares equivalent wrist rolls using the measured TCP. The axis points
  out of the object toward the approach. Recess is the finger offset from TCP
  to the desired contact center in metres along local +X. The returned pre,
  contact and turn poses require explicit moves. The native planner owns
  collision checks and execution.
- Each returned motion includes `command_s` for the time spent dispatching
  the native action, and `remaining_s` sampled immediately after that action.
  The current revision also supplies `rejection_context` on repeated nearby
  endpoint IK failures. This extra field was developed after the two M3
  runs. Count only zero-step rejections for the same arm since the last
  applied action and within 30 mm of the current target. The third such
  rejection adds the count and command time to the response. This diagnostic
  never blocks an action. Inspect it in loops before requesting another pose.

### Two-hand geometry and depth tracking

With the same trusted SSH host file and a fresh label, the coordinated profile
enables the zero-shot settings above. The model still controls every action.

```sh
cd runs/llm4robot8-20261218
R5_JOINT=1 R5_GPU=1 R5_DEV_SEED=73002 python -u batch.py joint-next L3-02
```

The shipped R5a hand model includes fixed wrist hardware, palm and fingers.
It uses the public arm names and measured opening. Replace this geometry and
the kinematics for different hardware. All distances are metres.

- In `robo.shaft_grasps`, the signed axis points toward the end that must
  remain accessible. The tool compares both finger orders. A smaller
  `mount_extent_m` means less protrusion toward that end.
- `robo.clearance(arm,xyz,quat)` estimates the gap from the moving hand to
  conservative boxes around the other hand at its current TCP. Positive
  values indicate separation. A nonpositive value flags overlap and does
  not measure penetration depth. `axial` and `presentations` screen the
  three endpoint pairs with a 3 mm margin.
- `robo.approaches(arm,center,axis,closing,obstacles,deg=15.,rise=0.,clearance=.03,recess=.010,symmetry=2,limit=6)`
  also samples wrist tilts about the closing line. Supply surrounding obstacle
  points from measured depth excluding hands and the workpiece. The preview
  checks pregrasp, contact and turn endpoints at the current jaw opening.
  It conservatively covers occupied 4 mm voxels with balls, then checks a
  3 mm margin. The returned `clearance_m` measures inter-hand separation.
  Unseen surfaces, the held part, finger closure, full arms and the swept
  path remain unchecked. The native planner makes the final decision.
- To follow a feature on a held object, capture
  `track=robo.watch(holder_arm,center,robo.observe(),points=None,radius=.011,recess=.010)`.
  After a motion of either arm, call `v=track(robo.observe())`. The optional
  Nx3 surface patch must come from the first frame. The default selects a
  narrow tube between the holder and feature. It is intended for long objects.
  The tracker tests rotations of up to 40 degrees about the estimated pinch
  line, comparing their projected optical depth with the new frame. It
  returns the new centre and world rotation only with sufficient ray
  support. A stale frame is an error. Occlusion or ambiguity may return
  `unknown`. A stationary hand and unchanged opening do not imply a stationary
  part. Inspect results for wrong initial localisation, in-hand translation,
  background matches or rotation about another axis.

See the [paired development results](../runs/r5-joint-20261218/report.md)
for the separate revisions and diagnostic replay. Native scores and object
poses are restricted to offline evaluation.

## General bimanual profile

Use `R5_GENERAL=1` for new comparisons of planning across tasks. The original
baseline and the `R5_JOINT` ablation remain available separately. On the client,
set `R5_KNOWN_HOSTS` as above and choose an unused tag.

```sh
cd runs/llm4robot8-20261218
R5_GENERAL=1 R5_DEV_SEED=73003 python -u batch.py general-next L2-05 L3-03
```

This profile uses the same tool guide on all eight tasks. The model receives
the native instruction without a separate task ID. The environment reports
whether it accepts synchronized actions through `sync_available`. Only the
native book task currently supports them. Reset reconstruction and scoring
remain benchmark-specific. This profile cannot be combined with
`R5_PRECISION`, `R5_CONTACT` or `R5_JOINT`.

The isolated worker receives camera geometry, heightmaps, kinematics and
[generic motion checks](../simpleharness/adapters/llm4robot/r5_motion.py). It does not load
the [legacy bindings](../simpleharness/adapters/llm4robot/legacy_bindings.py), object fits,
grasp templates, the pivot tracker or task-specific action sequences.
R5 robot geometry, fitted overview calibration, native wrist calibration,
joint limits and heuristic thresholds for gap changes remain explicit priors.

- `robo.preview(left=None, right=None, obstacles=None, margin=.003)` accepts
  at least one proposed world pose (XYZ metres, WXYZ quaternion). Omitted
  arms stay where measured. It checks endpoint IK for proposed hands and
  takes the more conservative of the two sphere-to-box hand separations.
  Supply observed obstacle points after masking hands and desired contact
  surfaces. The estimated gap to those points is capped at the requested
  margin. Missing points, arm links, closing motion, payloads and paths
  remain outside the check. The call never dispatches a motion.
- `robo.transform(points, source, destination)` tests the hypothesis that
  world points move rigidly between two poses. `robo.support(points, frame,
  tolerance=.003)` counts matching and cleared depth rays. Compare multiple
  hypotheses with fresh frames. Hidden or missing depth gives no evidence.
- `robo.route`, `robo.reach`, `robo.orient` and `robo.axes` provide kinematic
  operations. Pose selection, arm assignment and action sequencing are
  chosen by the model. All gripper commands remain explicit.

See the [cross-task interface check](../runs/r5-general-20261218/report.md)
for the scope of verification.

## Checked bimanual motions

Set `R5_DUAL=1` on the same batch client to extend the general profile.
The [paired trial](../runs/r5-dual-20261218/report.md) uses the same model,
budget, calibration and simulator settings as the general baseline. Both
profiles leave object selection, targets, contact and action order to the model.

- `p = robo.pair()` reads both TCP poses in one state request. World poses
  are `(xyz, quat_wxyz)` in metres. Replace the snapshot after any action.
- `p.relative()` expresses the left TCP in the right TCP frame. Supply
  `left=` or `right=` to evaluate a proposed configuration.
- `p.arc(center, axis, deg, shift=(0,0,0), spin=True)` rotates both poses
  about a world line and then translates them in world coordinates.
  `spin=False` moves the positions with fixed world wrist orientations.
  Optional `left` and `right` inputs let the caller transform proposed poses.
- `p.coupled(arm, target, other=None)` applies the measured-to-target
  transformation of one wrist to the other pose. Both operations return
  `(left_pose, right_pose)`. They define endpoints only. The native planner
  determines trajectories and may change the relative pose along the path.
- `p.check(left=None, right=None, obstacles=None, margin=.003)` runs the
  general preview on the snapshot. Both `c.passed` and `c['passed']` work.
  A geometric preview can pass even if a backend disallows sync.
- `robo.dual(left=None, right=None)` sends one target via `move` or two
  via `sync`. A backend without sync returns a failed precheck for two
  targets. No sequential fallback or implicit gripper motion occurs.

For example, given a world point and angle chosen by the caller, this
function requests one synchronized move when the backend supports it.

```python
def rotate_pair(center, degrees, sync_available):
    p = robo.pair()
    targets = p.arc(center, [0, 0, 1], degrees)
    if sync_available and p.check(*targets).passed:
        return robo.dual(*targets)
```

The host rechecks endpoint IK and an estimated 3 mm minimum hand gap on
fresh readings for every move or sync, including direct calls. This fixed
threshold is a heuristic. Optional scene points and custom margins belong
to caller previews only. A blocked request returns `status='precheck_failed'`,
`ok=False`, `steps_used=0` and `precheck['reasons']`. It spends wall time
and appears in the cell log without consuming a native motion decision.
Gripper actions are unchanged. For a dispatched command, `pair_error`
compares planned and measured left-in-right transforms in metres and degrees.
It also exists for native rejections, where a motion may never have started.
Even zero error allows a common displacement of both TCPs or a slipping
payload. Verify object motion separately. These endpoint checks provide
no guarantee of collision-free paths, contact quality or hardware safety.

## Coordinated candidate search and planar tracking

Set `R5_COORD=1` on the batch client to enable both additions on top of
the checked bimanual interface. Both are read-only. For the paired runs
and offline limitations see [the experiment](../runs/r5-coord-20261218/report.md).

`robo.matches(left, right, first=None, shift=(0,0,0), openings=None,
margin=.003, limit=8)` reads one robot state. Supply two **lists** of
candidate poses in the current world frame, up to 16,384 combinations.
Use a small set of substantially different contacts to start. Repeated
inputs count as separate candidates.

- With `first='left'` or `first='right'`, the first hand must reach its
  proposed contact with the other hand parked. The optional world
  translation predicts where both contacts would be after a rigid carry
  without rotation. The shifted first hand must also clear the parked
  hand. With no first hand, the function only checks the joint goal.
- Both future targets are checked for endpoint IK and pair clearance.
  `openings` may override normalized jaw openings by arm for the future
  checks. Unspecified openings use current readings. The initial approach
  uses measured openings. No payload, scene point, link collision or
  interpolation constraint is imposed. A positive count is a geometric
  hypothesis. A fresh check at dispatch can still reject a chosen move.
- `m.eligible` counts eligible inputs on each side before pairing.
  `m.left_counts` and `m.right_counts` index the original lists, counting
  feasible partners. `m.count` includes every passing combination.
  `m.options` shows at most `limit` of them, ranked by partner count for
  the first hand, then gap, then joint displacement from measured state.
  Gap is capped at the greater of 20 mm and the chosen margin. Entries
  give original indices `i,j`, future poses `left,right`, `gap_m` and
  `travel`. Use the original lists for initial contact poses.

```python
def compare_contacts(left, right, translation, predicted_opening):
    m = robo.matches(left, right, first='right', shift=translation,
                     openings={'right': predicted_opening})
    return [(right[o.j], left[o.i], m.right_counts[o.j]) for o in m.options]
```

`robo.regions(groups, previous=None)` takes a dictionary mapping names
to Nx3 or HxWx3 world points. Select fresh points per name in each frame.
The returned dictionary can be passed as `previous`. Per-region fields
include occupied 2 mm XY cell count `n`, visible extent center `center`
with median Z, center change `delta`, edge score `edge_fraction`,
apparent planar angle `yaw_deg` and change `dyaw_deg`. Missing quantities
are `None`. A missing angle breaks continuity. Start a new reference
after a gap. The score is a measure of visible edge support.

```python
before = robo.regions({'a': points_a, 'b': points_b})
# Obtain fresh, independently selected points after motion.
after = robo.regions({'a': fresh_a, 'b': fresh_b}, previous=before)
print(after['a'].dyaw_deg, after['b'].dyaw_deg)
```

This assumes straight perpendicular edges in the XY projection. Relative
angles wrap every 90 degrees. Use closely spaced observations with motion
well below 45 degrees. An occlusion, a changed mask or an erroneous edge
can still change the inferred branch and introduce a persistent 90 degree
error. Translation estimates describe the visible extent. No visual
correspondence, force feedback, object identity or physical support is
inferred. Verify contacts separately before continuing.

## R5 geometry and coordination experiment

Use `R5_STAGE` on the client with a fresh tag. The client sets the general,
zero-shot and calibrated overview flags on the host. Leave other tool switches
unset. Keep the archived development seed fixed across all four stages.

```sh
R5_STAGE=D R5_DEV_SEED=73001 R5_GPU=1 \
  python -Bu runs/llm4robot8-20261218/batch.py trial-d-01 L3-03
```

| Stage | Additions to the previous stage |
|---|---|
| A | Public robot state, RGB-D, calibrated camera, movement and gripper commands, native synchronization if available, rejection history |
| B | World poses of both chains, joint margin, independent FK and IK |
| C | Shared reach samples, contact pairing, endpoint checks and relative endpoint error |
| D | Motion preview, object-relative waypoints, sampled path warnings and jaw feedback |

All stages receive the same instruction for a given task and the same budget.
One model controls both arms. The prompt describes the available tools in
each stage. Task IDs, reference trajectories and simulator scores are excluded.
The simulator determines which tasks permit simultaneous dispatch.

`simpleharness/adapters/llm4robot/r5_body.json` contains static R5a URDF joint transforms, TCP
offset and coarse collision spheres. To regenerate on the R5 host, use
Python 3.11+ and the matching archived body sphere export.

```sh
python tools/llm4robot/export_r5_links.py \
  ../PhysLadder/configs/robots/r5_video_20261015.toml \
  runs/r5-joint-20261218/robot.json > /tmp/r5_body_check.json
cmp /tmp/r5_body_check.json simpleharness/adapters/llm4robot/r5_body.json
```

Starting at B, `robo.links(arm, joints=None)` returns world poses from the
base through link6 and the TCP. Base transforms are estimated from measured
joints and TCPs. At C, `robo.shared(points, left_q=None, right_q=None)`
returns an N by 2 boolean mask for the supplied poses, defaulting to current
wrist orientations. The automatic workspace summary uses a specified
downward orientation at 66 discrete points. A positive result means each arm
can separately reach that point. Check hand clearance for a concrete pair.

At D, call `robo.sweep(left=None, right=None)` with one or two target
poses. For a rigid grasp, `robo.object_path(center, axis, deg, shift=(0,0,0))`
rotates both current poses about a world axis and applies a proportional
world translation. It tries 1, 2, 4 and 8 segments until a sampled route
passes. Set `steps` to request a specific subdivision. With `spin=False`,
wrist orientations stay fixed and the rigid relative pose check is skipped.
Both calls are read-only. Replan from measured state after each movement.

The preview chooses nearby IK solutions and samples joint interpolation
at intervals of at most 0.05 radians per joint. Warnings cover inter-arm
gap below 3 mm, self-overlap outside two adjacent links, TCP spacing more
than 5 mm beyond the range at waypoint boundaries and, for rigid object
paths, relative drift above 5 mm or 3 degrees. This approximation omits
payloads, scene obstacles, contact forces and the actual native trajectory.
A passing endpoint check automatically triggers a D preview before dispatch.
The result is advisory, returned in `t.precheck['path']` with post-command
notes in `t.feedback`. Call the preview explicitly to review a path before
sending it. A grip warning uses aperture changes alone. Verify the object
visually. No physical robot safety validation is implied.

## End-on regrasp in stage I

Set `R5_STAGE=I` to add two optional operations to H. They run inside the
isolated simulation worker. The policy must select the active arm, estimate
the workpiece geometry, and determine whether the other arm can support
the assembly independently during release. Only the active arm moves.

* `robo.refine_axis(points, pivot, axis, radius, span)` accepts an N by 3
  world point cloud in metres. Point the axis toward the exposed end.
  `span=(near,far)` bounds the visible cylindrical region behind the pivot.
  A fit requires at least five consistent sections covering 45% of the
  span. The return value is a corrected point in the original transverse
  plane and a unit axis, or `None` if evidence is insufficient. This fit
  cannot measure axial slide or rotation about the axis.
* `robo.regrasp_turn(arm, locate, closings, deg, depth, gap, release, rise=0.,
  clear=.012, bias=(0,0,0), tolerance=.002, execute=False)` previews a
  release, wrist reset, approach, closure and one loaded turn. Supply
  candidate world closing directions and a read-only `locate()` callback
  that returns a freshly observed grip point and outward axis, or `None`.
  Both jaw widths are in metres. Use a measured selective `gap` and a
  `release` wide enough for free rotation. The axial stand-off is `depth`
  at contact and `depth + clear` at reset. Preview invokes the callback and
  plans from the measured state. It does not dispatch motions.
* With `execute=True`, the callback runs again after each release, reset,
  approach and closure. Check `ok`, `phase`, `reason`, and any `stroke`
  result before further commands. A blocked close may indicate load.
  Aperture cannot identify the contact or rule out slip. On failure, inspect
  the scene again. The active hand may be open or partway through a stroke.
  Wrist rotation during the unloaded reset is excluded from stroke feedback.
  Neither wrist angle nor candidate reachability proves workpiece progress.

For the one-turn L3-02 development goal, use the following audit on the R5
host after the native run has finalized.

```sh
python -B tools/llm4robot/score_one_turn.py runs/eval/L3-02_hstudmax73001
```

The audit uses the native signed relative angle accumulated during bimanual
grip after pickup. It records the first decision reaching 2π radians and
whether the final net angle remains above or equal to the threshold. It
also reports native removal success independently. Keep replay diagnostics,
model runs, and modified contact profiles separate. This audit never changes
the native result, exposes scores to the worker, or stops an episode.

### Development reset

With the default `studmax` profile, L3-02 now uses `R5_NUT_START=one_turn`.
The adapter verifies the archived poses first, then moves the nut along the
measured rod axis by six pitches at reset. This leaves 1.5 mm of engagement.
The native detachment test is unchanged. Set `R5_NUT_START=original` to
reproduce the older 10.5 mm development reset. Use both
`R5_CONTACT_PROFILE=stock R5_NUT_START=original` for original assets and
placement. For other tasks the reset option has no effect.
