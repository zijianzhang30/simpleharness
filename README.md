# SimpleHarness

[统一执行与验证记录](docs/shared-harness.md) · LLM4Robot-Bench / RoboTwin / RoboDojo / LIBERO-Pro · LLM4Robot 真机只读观测

从 [执行循环](simpleharness/core/episode.py) 开始读代码。一次动作经过 [双臂控制器](simpleharness/manipulation/aligned.py)、[夹爪反馈](simpleharness/feedback/grip.py) 和相应的 [平台适配器](simpleharness/adapters/)。[目录与兼容说明](docs/shared-harness.md#源码目录) 标出了旧文件的新位置。[实验入口](experiments/) 包含评测配置、离线消融与结果核查。

LLM4Robot-Bench · [运行说明](docs/llm4robot.md) · [L3-02 拧螺母统一设置和计分](docs/llm4robot-nut.md)

RoboTwin 2.0 · [六项双臂任务结果与 50 题无 Skill 评测](docs/robotwin.md) · [通用操作反馈与自标定](docs/manipulation.md)

SimpleHarness runs persistent Python cells on an existing H2 robot host. The interaction mode gives the model wrist RGB, optional fixed-camera RGB and measured robot state. It records each action and its outcome automatically. A separate calibrated mode remains available for earlier experiments.

## Paired Python Cells on LIBERO-PRO

The main development profile uses H2's native `python` and `finish` tools. The model
writes ordinary Python against `robo`, `memory`, `look` and NumPy. One Cell may
perform several guarded actions. The controller still checks motion and gripper
feedback. Only the simulator determines success. A single model runs by default.

Start with an initial state check on an existing H2 host. This command does not call a model.

```sh
python -m tools.run_rgb results/setup --paired-cells --boot-only \
  --suite libero_10_swap --task 5 --seed 10 --turns 38
```

Remove `--boot-only` and use a fresh output directory to run a model episode. Set the
horizon and reset cost for your host. A Python tool call may contain multiple actions.
Its budget differs from a cap on model replies. The host enforces a wall time for
the episode. The separate duplex planner's per-Cell timer does not apply.

* Inputs start with the 256 × 256 agentview and wrist images in that order.
  LIBERO paired Cells keep the native fixed camera orientation by default.
  Use `--mirror-agentview` to align left and right with the episode video.
  RGB, depth, pixel queries and projected marks share that orientation. Wrist images,
  world axes and saved calibration fits keep their original convention. Use
  `--legacy-agentview` to explicitly request the native fixed view. Capture calibration
  frames in the original sensor orientation.
  The prompt includes their frame IDs and the measured six-dimensional pose.
* Each subsequent nonterminal Cell returns the current pair, up to five measured
  transitions and optional stall evidence, followed by any explicit `look` images.
  The full episode history stays in memory. Variables and functions persist.
* `--paired-cells` selects dual RGB, guarded segments, M3 trajectory control, body
  information and motion diagnostics. Depth remains optional. For the calibrated
  variant supply the [saved calibration inputs](docs/self-calibration.md).
  Using `--pixel-to-3d` alone instead selects simulator camera metadata.
* The previous wrist and duplex configurations remain available separately.
  Pass only one of `--paired-cells` and `--duplex`.

### Optional recovery feedback

Add `--stall-recovery-hint` to `tools.episode` or to `tools.run_rgb --paired-cells`
to include a short recovery prompt in the existing observation after the second
consecutive stalled move. It appears once per streak, when a valid motion review
is available. The initial prompt, tools, views and motion controller stay unchanged.

`observation.recovery.moves` summarizes the two moves in chronological order.
`hand_xyz_gain_mm` reports the reduction in distance to each move's own XYZ goal.
When diagnostics are available, `tail_gain_mm` covers only the last `last_ticks`
control steps. A positive gain can occur while a grasp slips or a door stays
still. The hint preserves unknown holding feedback. It never schedules a retry.
The host logs each hint in `events.jsonl` as `stall_recovery_hint`. This experiment
is off by default.

### Measuring a calibrated RGB-D crop

Pass `--region-measure` to `tools.episode` or to a calibrated
`tools.run_rgb --paired-cells` episode. Add `--no-heightmap` to isolate
the measurement tool. The option is off by default.

```python
frame = robo.observe("agentview")
region = robo.measure(frame.id, (top, left, bottom, right))
if region is not None:
    print(region.center, region.size, region.yaw, len(region.points))
```

Use original frame pixels with exclusive bottom and right boundaries.
The optional `z_band=(min_z,max_z)` filters world heights in metres,
including both endpoints. Fewer than five valid samples returns `None`.
The tool uses the camera pose saved with the frame and consumes no motion steps.

* `center` and `size` are the midpoint and extent of the 5th to 95th
  percentiles on each world axis. `points` contains all valid, filtered
  world XYZ samples as a read-only NumPy array.
* `yaw` is the principal XY axis in radians from +X, modulo pi in
  [-pi/2, pi/2). It uses percentile-clipped XY coordinates and returns
  `None` for degenerate clouds or a principal standard deviation ratio
  at or below 1.2. It does not prescribe a gripper angle.
* Background and occluders count. A crop inside a container can measure
  its rear wall. Compare separate rim crops to estimate an opening.
  The visible spans alone cannot establish object dimensions or clearance.

### Previewing an action in paired Cells

Use `--world-marks` and `--dry-run-moves` independently or together with
`tools.episode` or `tools.run_rgb --paired-cells`. Both are off by default.
For single-point experiments add `--no-heightmap`. The following Cell uses
both previews and issues no motion.

```python
fixed = robo.observe("agentview")
wrist = robo.observe("wrist")
goal = list(fixed.state.pose6)
goal[2] += 0.05
print(look([fixed.id, wrist.id], world=[goal[:3]]))
check = robo.move(pose=goal, dry_run=True)
print(check.status, check.ok)
```

* `look(..., world=[xyz, ...])` projects up to 32 robot-frame points in metres
  using each saved camera pose. Cyan crosses are drawn over the RGB copy,
  including points behind visible surfaces. Existing pixel marks are red.
  The return value is grouped by frame, then by point, in original
  `(row, col)` coordinates. Points behind the camera or outside the frame
  return `None`. Cropping hides out-of-crop marks without changing coordinates.
  Use only calibrated views. The LIBERO launcher uses the same camera setup
  as `pixel_to_3d`. A custom `bind_rgb` host can supply `camera_reader` with
  `world_marks=True` and no depth reader for RGB-only projection.
* `robo.move(..., dry_run=True)` checks one pose or delta from the measured
  state. The result has `target`, `status` and `ok`. Only `verified` gives
  `ok=True`. An `ik_unverified` result is inconclusive. `unreachable` is a
  reach-limit rejection. The check creates no motion transition, consumes
  zero control steps, and does not advance a simulated robot state.
  `grip`, `via` and `phases` are unavailable for a preview. Live commands
  repeat their own checks. Neither preview establishes collision clearance.
* For a hardware port, supply a reach check for the installed arm, joint
  limits and tool frame. The LIBERO implementation uses Panda kinematics.
  Check camera calibration on the actual rig before interpreting overlays.

### Experimental motion planning

[cuRobo setup and limitations](docs/curobo.md) covers optional open-gripper LIBERO planning below the existing Cell API. The default controller is unchanged.

### Comparing motion budget prompts

Use `--no-heightmap` for the calibrated single-point baseline. To test the
effect of step estimates, keep that flag and add `--motion-budget-hint`.
These switches work with both `tools.episode` and `tools.run_rgb --paired-cells`.
The optional hint computes nominal control costs for a 20 cm transfer at two
speeds and for a transfer with a simultaneous turn. The examples use the same
trajectory planner as the simulated Panda. Settling, tracking errors and
contact can change the actual cost. The hint leaves commands, tolerances,
step limits and stall handling unchanged.

### Replanning a rejected path

With trajectory motion, `robo.move(pose=goal, via=points)` checks the blended
path against the measured pose and remaining control budget before dispatch.
A local path rejection returns `t.status == "rejected"`, `t.ok == False`,
`t.steps == 0` and an explanation in `t.error`. In segmented Cells the rest
of that Cell cannot move the arm. Inspect the feedback and replan in the next
Cell, for example by stopping at a sharp turn. Earlier actions in the Cell
remain committed.

The driver checks the trajectory again using fresh feedback. The harness
retains the motion lock for lost feedback, driver transport errors and
interrupted execution. A zero step counter alone cannot establish that a
command was never dispatched.

### Asynchronous visual critic

For a paired Cell episode use `--model gpt-6-astra --critic-model gpt-6.1-terra`
with `tools.episode` or `tools.run_rgb --paired-cells`. This optional mode
excludes the planning advisor. Only the executor can command the robot.

The critic receives the task, initial fixed view, latest fixed and wrist
views, gripper opening and recent motion statuses. It does not receive
the executor's code, object identities from the simulator, or a task score.
It can review changes of gripper command and repeated stalled moves at
Cell boundaries, with a maximum of three requests per episode. A Cell
containing multiple actions is reviewed at its final state.

Only a warning reaches `observation.advisor`, with the reviewed frame IDs
and step. The executor must verify it against the current observations.
The warning can survive a normal move for up to two feedback cycles.
Changed grip, a possible slip, lost history, an error or episode end
invalidates pending feedback. The critic cannot gate or stop an action.
Log files are `critic_events.jsonl`, `advisor.jsonl` and `advisor_timing.json`.
Count these additional model calls separately in comparisons.

### Optional visual advisor

Add `--model gpt-6.1-terra --advisor-model gpt-6.3-astra --async-advisor` to a
live `--paired-cells` command to run the two models concurrently. Only the
executor has robot tools. The advisor receives a snapshot of the task, paired
RGB, measured state and recent transitions. It plans at startup and can
recheck up to twice per episode, starting on the first failed move.

At each Cell boundary the executor receives completed, relevant advice once
in `observation.advisor`. It continues immediately if no advice is ready.
A gripper action, possible slip or missing motion history invalidates pending
advice. Successful motion also invalidates a local recovery suggestion.
The advisor cannot interrupt a Cell or intervene after `finish`.

Omit `--async-advisor` for the serial comparison. The executor then waits for
the initial plan and requests a recheck after two consecutive failed moves.
The episode directory contains `advisor.jsonl` and `advisor_timing.json`.
Use `combined_policy_s` to compare modes. It includes serial startup advice
and counts overlapping work only once. Use `result.json`'s `total_wall_s`
for comparisons that include environment setup.

## Interaction mode on LIBERO-PRO

For the optional streaming planner, guarded free-flight prefetch and blended waypoints,
see [Duplex execution](docs/duplex.md). Pass `--duplex` to the RGB launcher in a fresh
simulation. Existing Cell runs keep their original scheduling by default.

For [six-degree-of-freedom motion](docs/six-dof.md), use the M3 trajectory
controller or duplex mode. Use `robo.state().pose6` for the measured hand pose.

Install with `python -m pip install -e .` in the existing H2 / PyRUA-Lean environment. The simulator process also needs this package and RPent on its Python path. The launcher uses the host's LIBERO configuration, reset protocol and model access. Start with a fresh output directory for every run.

```sh
python -m tools.run_rgb results/init --suite libero_10_task --task 8 --seed 41 --boot-only
python -m tools.run_rgb results/episode --suite libero_10_task --task 8 --seed 41 --model gpt-6.2-sol
```

The first command checks the simulator, initial wrist image and joint readout without a model call. The second runs one episode. The default horizon is 520 simulator steps including reset settling. Match the host reset settings before comparing layouts. The development pilot used 10 settling steps. A standard installation may use a different count.

### Two RGB views and guarded action segments

Use this profile for a fresh Panda episode with both cameras and feedback between actions. It keeps the four robot calls. The example has 290 control steps after the host's 10 settling steps. For a separate 500-step diagnostic use `--max-episode-steps 510` on that host.

```sh
python -m tools.run_rgb results/dual --suite libero_goal_swap --task 3 --seed 7 \
  --max-episode-steps 300 --reset-steps-used 10 --memory-mode M3 --trajectory-motion \
  --body-description --dual-rgb --segment-cells
```

The two new switches are independent. Omit both for the previous wrist-only behavior. Planar experiments and archived stall continuations keep their original inputs.

* `--dual-rgb` sends initial high-resolution RGB in the order **agentview, wrist**. Every subsequent recorded endpoint has two 256 × 256 frames with distinct IDs, the same state and the same timestamp. Both are saved even if the model displays neither. Wrist IDs remain the transition endpoints. `memory.search(frame=id)` accepts either view. M3 still shows wrist evidence on a stall. Depth requires a separate opt-in. Intrinsics, extrinsics and object labels remain hidden.
* `--segment-cells` enables adaptive motion in M3 and prompts the model to group compatible actions. The model chooses the actions and where to inspect images. The runtime records each action, returns a compact `segment` summary and pauses further commands in that Cell when `t.ok` is false. Reads remain available. A controller fault can disable motion for the episode. The suggested group size of two to four is guidance. Every physics step still counts.
* `t.ok` is a local continuation check. Motion requires a reached target. A stationary gripper command requires a settled gap, and closing additionally requires `holding is True`. Episode end, an error or no remaining steps stops continuation. While carrying, inspect `holding` separately, including for `move(grip=...)`. A gap can reflect contact with a fixture. Check the image whenever a new decision depends on object motion. Only the environment judges task success.
* When the environment ends mid-action, the segment includes `terminated`, `truncated` and a `finish` instruction even if the last move has status `not_reached`. Stopping the episode and reaching a commanded pose are independent events.

In a Cell with previously chosen, clear waypoints `p1` and `p2`:

```python
t = robo.move(pose=p1)
if t.ok:
    t = robo.move(pose=p2)
if t.after is not None:
    scene = memory.read(frame=t.after, camera="agentview")
    look([scene.id, t.after])  # Same instant, fixed view first. Shown after this Cell.
```

For an embedded H2 host pass `dual_rgb=True` to `install_recorder`, `toolkit_for` and `prompt`. Pass `segment_cells=True, adaptive_motion=True` to both `toolkit_for` and `prompt` with the M3 toolkit and monitored gripper. The launcher verifies initial image order. The simulation example supplies no task-specific motion sequence.

### Optional V2 recovery feedback

The four robot calls and the motion controller are unchanged. The following
experiment options are off by default. Use a fresh episode with M3,
`--trajectory-motion --segment-cells --body-description --dual-rgb` to reproduce
the base controller and camera configuration. The three V2 profiles are cumulative.

| Profile | Add to the preceding profile | What changes |
| --- | --- | --- |
| V2.1 | `--motion-diagnostics` | Add measured motion residuals, lag and joint margins |
| V2.2 | `--embodiment` | Add general guidance about physical contact, clearance and changes to the scene |
| V2.3 | `--adaptive-memory` | Compare recent interrupted moves with wrist and current global RGB |
| Extra view | `--recovery-birdview` | Render one overhead RGB image on recovery only |

For the three upgrades, without a third camera, on a host with ten settling steps:

```sh
python -m tools.run_rgb results/v23 --suite libero_10_task --task 3 --seed 14 \
  --max-episode-steps 530 --reset-steps-used 10 --memory-mode M3 --trajectory-motion \
  --segment-cells --dual-rgb --body-description --motion-diagnostics --embodiment --adaptive-memory
```

**Motion diagnostics.** A measured move carries `t.diagnostic`. With diagnostics
enabled, gripper actions and missing feedback return `None` in that field. The signed residuals
point from the measured pose toward the command, in metres and wrapped radians.
The progress fields give the decrease in position error and maximum requested
angular error over `recent_ticks`. The 20 Hz trajectory controller uses the last
five ticks or fewer for a shorter motion. Missing samples produce no gain estimate.
The nearest joint uses one-based numbering. A failed move, remaining joint margin
below five degrees or a possible slip generates a compact Cell diagnostic. A drop
of at least 4 mm in width after a stable grasp indication under an uninterrupted
close command flags a possible slip. Neither that signal nor a stall proves the
object's state. No diagnostic commands any motion or overrides the original checks.

**Adaptive feedback.** The runtime summarizes up to three consecutive interrupted
moves under the same grip command. The first wrist image and latest wrist image
give the endpoints. With dual RGB enabled, the current fixed view is included.
The evidence labels the image indices and steps. Empty settled closes and possible
slips also trigger feedback. A gripper action, changed grip command or successful
move breaks an interrupted series. The runtime discards pending evidence when
the episode ends. No cross-episode retrieval or task-specific program is loaded.

**Overhead ablation.** The optional camera uses the LIBERO scene's `birdview`
renderer at 256 × 256, only when emitting recovery feedback. It consumes no
physics steps. It adds an image to the model input and requires another physical
view for real deployment. The camera does not add a frame to the wrist and
agentview memory. For a two-camera comparison leave this flag off. The experiment
does not enable depth, camera matrices, point clouds, SAM, VLA or task skills.

### Paired XY alignment

The optional `--planar` experiment uses the red-ringed plate in the upper-drawer scene as a stationary visual target. It changes the task to centering the plate at wrist pixel (128, 128). Use the same LIBERO-PRO 1.0 host and reset settings for both conditions.

```sh
for seed in 3 7 12 16 28 33; do
  for mode in A B; do
    python -m tools.run_rgb "results/xy-${seed}-${mode}" --suite libero_goal_swap --task 3 --seed "$seed" \
      --max-episode-steps 300 --reset-steps-used 10 --memory-mode M3 --planar "$mode" --turns 12 --seconds 360
  done
done
```

A asks for direct visual corrections. B asks for two independent 10 mm probes and a model-written estimate from measured displacements. No fitted mapping or target measurements are supplied. Both conditions start with a fresh memory, a 256 × 256 wrist image, an open gripper and 80 control steps including all probes. The host commands fixed height, pitch and yaw. Check measured rotation and height drift in the recorded frames. The 2 mm position tolerance is scoped to this mode. The standard RGB default remains 12 mm.

Use the center of the white disk inside the rings on the last wrist image to score distance to the target. Count distances at most 5 pixels as aligned. The native drawer success flag still refers to the original task. Verify the paired initial image and pose, and subtract the setup steps in `setup.json` from total physical steps. Subtract the sum of `elapsed` in `timing.jsonl` from `policy_wall_s` to estimate wait time outside tools. This includes network and client overhead. The experiment measures a prompted two-probe strategy, with no claim about spontaneous selection of probes.

### Closed-loop Cell timing

Condition C uses the same simulator, camera, starting positions, control allowance and score. Sol generates one bounded Python Cell through structured output. The Cell runs in the regular H2 runtime and controls when to read RGB, how to estimate alignment and whether to move again. If it raises a recoverable error or does not confirm alignment, the host can request one repair using the latest wrist image and remaining budget. A simulated episode ends after at most two generated Cells. The runtime does not supply a target detector, motion mapping or score.

```sh
python -m tools.run_rgb results/xy-3-C-high --suite libero_goal_swap --task 3 --seed 3 \
  --max-episode-steps 300 --reset-steps-used 10 --memory-mode M3 --planar C --seconds 360 --loop-effort high
```

Use `--loop-effort low` with a different output directory for the lower-effort diagnostic. Run on the Linux simulator host in a dedicated main process. Each Cell has a 30 second execution deadline within the episode time limit. The fixed two-Cell cap replaces the interactive turn budget for C. Model generation has no external tools. Recordings and controllers stay behind the existing RGB Cell boundary.

In C, `result.json` includes the generated Cell times, token summaries, model-reported alignment and steps after setup. Verify alignment separately from the recorded wrist frames. Match the frame state step to `wrist.png`, and use the frame timestamps in `events.jsonl` to find the first observation within tolerance. Compare that latency separately from session duration. C returns after executing the generated code and has no final chat round trip.

### Comparing memory delivery

Use the same task, model, seed, controller, horizon, reset settings and prompt in both modes. On a host already configured for 10 settling steps, a paired upper-drawer example is

```sh
python -m tools.run_rgb results/upper-m1 --suite libero_goal_swap --task 3 --seed 20 --max-episode-steps 300 --reset-steps-used 10 --memory-mode M1
python -m tools.run_rgb results/upper-m2 --suite libero_goal_swap --task 3 --seed 20 --max-episode-steps 300 --reset-steps-used 10 --memory-mode M2
```

Set `--reset-steps-used` to the actual settling cost in the host. This reduces the reported budget, caps stationary gripper actions and suppresses feedback at the horizon. The simulator controls reset behavior. Confirm that the task instruction requests opening the top layer and putting the bowl inside.

* **M1** (default) records eligible events for analysis without sending extra information. Model-initiated history access stays available in all modes.
* **M2** adds one `interaction_memory` packet for the latest qualifying event at the end of a Cell. It includes the action IDs, requested and measured changes, and frame IDs mapped to zero-based image positions. Whole RGB arrays already displayed in that Cell are reused. Displayed crops and annotations do not replace the original frames. No automatic motion or new camera capture occurs.
* Qualifying events include a missed target, step limit, controller block or timeout. Two consecutive translations of at least 3 mm that each leave at least 80% of the requested distance unresolved select both transitions. Explicit gripper errors, zero-step commands and opening changes over 2 mm opposite to the command also qualify. These thresholds are pilot settings. A stationary gripper can indicate contact.
* Terminal state, missing post-frame or exhausted control budget suppresses automatic retrieval. A Cell can issue several actions before receiving feedback. Inspect `latest_transition` and the selected transition IDs to distinguish history from the most recent state. This mechanism cannot interrupt an ongoing servo call.
* Compare `retrieval` events in `events.jsonl` using `provided`, `added` and `image_indices`. Check actual tool output for delivery, the native success predicate for completion, and the step ledger for motion cost. Delivery alone does not establish causal use.

### Stationary gripper feedback

Fresh LIBERO RGB episodes in M1, M2 and M3 use the measured Panda finger gap for `robo.gripper(1)` (close) and `robo.gripper(-1)` (open). One call records a single transition. Every physical step counts against the budget. The adapter stops when three consecutive gap readings span at most 0.5 mm, after 20 steps, at the remaining budget or on episode end, whichever comes first. The trace stores these readings in `gripper_progress.gaps_m`.

* In paired Cells, `--confirm-open` additionally requires all three stable readings to be at least 70 mm for a stationary open command. This Panda-specific threshold prevents a stationary grasp width at the start of release from counting as open. An incomplete opening at the cap returns `settle_timeout`. The option can consume more steps and leaves close commands and moving grip commands unchanged. The first logged frame records the option when enabled.
* Check `settled`, `opening_m`, `holding` and `control_steps_left`. A settled grip has status `commanded`. The gap can indicate an obstruction, including a fixed surface. Confirm that the intended object follows the hand using wrist RGB.
* If the gap keeps changing until the step cap, `settle_timeout` pauses motion for the rest of the Cell. M2 and M3 return paired observations when budget remains. With zero steps left, a fresh gripper request returns `no_steps` and leaves the last command unchanged.
* The first recorded frame identifies the gripper profile for stall replay. Older archives keep their original fixed-duration grip. Bare `bind_rgb` integrations retain the host's own gripper behavior.

By default the policy receives RGB and robot state without depth, camera intrinsics or a camera-to-robot transform. Physical deployment still requires a consistent end-effector frame, measured finger width, robot-specific motion limits and stop handling. Validate timing and gap thresholds on the target controller.

### Optional aligned depth

Add `--aligned-depth` to a fresh episode for metric depth on each enabled view. Leave it
off for the original RGB-only prompt, observations and renderer. The four robot calls,
control loop and initial high-resolution RGB previews stay the same.

```python
f = robo.observe("wrist")
z_m = f.depth[128, 128]
saved = memory.read(frame=f.id)
print(saved.depth.shape, saved.rgb.shape, z_m)
```

`f.depth` is a read-only float32 array on the same 256 × 256 grid as `f.rgb`. Use
`[row, column]` in the original frame, before any display crop or zoom. Values are
metres along that camera's optical axis. Missing samples are NaN. A depth value alone
does not give a gripper displacement. The policy chooses end-effector commands and
the controller drives the arm. The policy receives no world coordinates from pixels.

The simulator converts its depth buffer with the near and far clipping distances and
flips both RGB and depth vertically. It saves aligned depth for each recorded view.
Each access to the depth property logs a `depth_read` event with frame, camera,
step and Cell. Repeated indexing of a cached array generates no further events.
This is ideal simulated depth. A hardware adapter would need registered RGB-D images,
matching timestamps, metric units and invalid-sample handling.

For a custom host, call `configure_depth(env_server, True)` before environment creation
and set `aligned_depth=True` on `install_recorder`, `toolkit_for` and `prompt`.

### Optional calibrated pixel conversion

`--pixel-to-3d` enables aligned depth and calibrated measurements. Use it with a saved
or live frame from either enabled camera.

```python
f = robo.observe("wrist")
xyz_m = robo.pixel_to_3d(f.id, (120, 137))
print(xyz_m)
```

The input is a zero-based integer (row, column) on the original 256 × 256 RGB grid.
The result is the visible surface point in the world frame used by `robo.move`,
in metres. Missing depth returns `None`. Unknown frame IDs and invalid indices
raise an error. The call never moves the arm or selects a grasp point.

The recorder keeps a copy of the intrinsics and camera-to-world transform per
camera and step. Reading an old wrist frame uses the wrist pose at capture time.
The point may be stale if the scene has changed. The policy receives no matrices
or object poses. Each query logs its pixel, frame, step, view, depth and result
as a `pixel_to_3d` event, separately from direct `f.depth` reads.

To inspect a rim or divider in a Python Cell, centre a top view on a measured point.

```python
if xyz_m is not None:
    h = robo.heightmap(f.id, xyz_m[:2], n=41, cell_m=.01)
    print(h)
    print(h.xy(20, 20), h.z[20, 20])
```

Rows increase along world X and columns along world Y. Choose an odd grid width
from 3 to 81. Each cell stores the highest observed world Z in metres from that
single frame. `h.xy(row, col)` gives the cell centre even if depth is missing.
The printed symbols use the 5th to 95th percentile range for contrast.
`h.z` retains the original measurements. Unknown cells (`?` or NaN) can be
occluded. Low readings alone cannot establish clearance. Recheck after motion
or from another calibrated view. This calculation uses only the recorded
depth and pose, issues no robot commands, and logs a compact `heightmap` event.

For a custom LIBERO host, enable both `aligned_depth=True` and `pixel_to_3d=True`
on the recorder, toolkit and prompt. On hardware this mode needs registered
metric depth, calibrated intrinsics and a camera-to-motion-frame transform
at exposure time. For an eye-in-hand camera this includes hand-eye calibration
and synchronized robot poses. The RGB-only and depth-only profiles remain available.

### Optional Panda body description

For a fresh LIBERO RGB episode, add `--body-description` to show Panda geometry, joint limits and H2 angle conventions in the prompt. The default stays off for paired comparisons. Use the same seed, task, controller and budgets for both runs. Planar tests and archived stall replay retain their original prompts.

```sh
python -m tools.run_rgb results/upper-body --suite libero_goal_swap --task 3 --seed 28 \
  --max-episode-steps 300 --reset-steps-used 10 --memory-mode M3 --adaptive-motion --body-description
```

With the option enabled, `robo.state()`, `robo.observe().state` and `memory.read(frame=id).state` include two world-frame unit vectors. `approach_axis` points toward the fingertips and `jaw_axis` runs along the opening direction toward finger 1. These are the +Z and +Y columns of the measured hand rotation, respectively. The grip site's local X axis has the opposite sign to `jaw_axis`. A three-element move target still specifies the grasp point in metres.

The dimensions use the stock robosuite Panda MJCF and finger collision mesh. The hand-to-grip offset is 97 mm, nominal maximum opening is 80 mm, and the tip reaches about 9 mm past the grip point. The adapter derives both axes from the current hand quaternion on each state read. No additional observation, camera calibration, motion, new robot call or task-specific instruction is required. Other robot models need a verified tool frame, geometry and angle convention.

When embedding the adapter, pass `describe_body=True` to both `libero_rgb.toolkit_for` and `libero_rgb.prompt`.

### Optional Panda model in memory

Add `--robot-model` to a fresh RGB run to enable `body = memory.robot_model()`.
The host parses the installed robosuite Panda arm and gripper MJCF once. Each read returns an independent
copy of the kinematics and logs a `robot_model_read` event with the Cell number. The prompt requests one
read in the first Cell. The variable persists throughout the episode. Current joint readings still come
from `robo.state()`. This option adds no motion, images, scene data or camera calibration.

Each transform uses parent-relative `xyz` in metres and a normalized `xyzw` quaternion. The chain runs from
link0 through `arm` in joint order, then `hand`, `mount`, `eef` and `grip_site`. Both `fingers` start at the
mount, with nested `tip` and then `pad` transforms. Apply the fixed transform before each local joint
rotation (arm, radians) or translation (fingers, metres). The pad box uses half sizes. This adapter
targets the stock Panda asset hierarchy and excludes meshes, scene state and dynamics.

For an embedded host, set `robot_model=True` on both `libero_rgb.toolkit_for` and `libero_rgb.prompt`.
Leave the option off to reproduce the previous prompt and Memory interface.

### Optional M3 motion monitoring

M3 combines M2 retrieval with early return from the LIBERO pose servo. Compare M2 and M3 to study execution cost. Keep M1 and M2 for experiments that vary only memory delivery.

```sh
python -m tools.run_rgb results/upper-m3 --suite libero_goal_swap --task 3 --seed 20 --max-episode-steps 300 --reset-steps-used 10 --memory-mode M3
```

The model issues one `robo.move()`. Inside that call the H2 adapter runs the native servo in windows of up to 10 control steps, preserving the requested gripper command and the original 150-step cap. The adapter requires H2 per-step recording. Only the two endpoints enter memory. The trace stores `progress.checks` rows as `[steps, position_error_m, pitch_error_rad, yaw_error_rad]`. Unrequested angular errors are zero.

Each window counts as progress if any requested error outside tolerance drops by at least 5% of its excess over tolerance. The required drop is capped at 2 mm for position and 0.01 rad for each angle. After four consecutive slow windows outside tolerance, the move returns `stalled`. These simulation settings allow slow final approaches. A stall indicates insufficient progress and cannot identify contact or collision.

After a stall, further motion and gripper requests in that Cell raise an exception. Reads remain available. The Cell feedback includes the measured change, paired wrist images and remaining step budget when available. The model can issue a new command next Cell. No recovery path is scripted.

For other backends, `StallDetector` accepts absolute errors sampled at consistent intervals for a fixed target. The host owns timekeeping, fresh measurements, trajectory tracking, interruption and confirmation of a stationary state. Fit the interval and thresholds to the hardware. Preserve the controller's fault and hold rules. The LIBERO adapter does not control hardware.

### Trajectory tracking on the LIBERO Panda

For fresh M3 episodes, `--trajectory-motion` enables trajectory tracking and the adaptive motion features below. To reproduce the previous controller, replace it with `--adaptive-motion`. Both modes use four robot calls, measured hand axes when enabled, stationary gripper logic and episode memory. The trajectory prompt also describes full hand orientation.

```sh
python -m tools.run_rgb results/upper-tracked --suite libero_goal_swap --task 3 --seed 7 \
  --max-episode-steps 300 --reset-steps-used 10 --memory-mode M3 --trajectory-motion --body-description
```

The example allows 290 control steps. For a separate 500-step diagnostic on a host that spends 10 steps settling, use a fresh output directory and set `--max-episode-steps 510`. Keep the seed, budget and model fixed when comparing controllers. An embedding host should pass `memory_mode="M3", adaptive_motion=True, trajectory_motion=True` to `libero_rgb.toolkit_for` and `adaptive_motion=True` to `libero_rgb.prompt`.

* A single `robo.move()` plans a straight line for the grasp point. Translation and rotation share a trapezoidal speed profile with triangular ramps on short motions. Five-value moves keep H2's projected pitch and yaw. Six-value moves track the full hand rotation along the shortest arc. Pass `six_dof=True` to `libero_rgb.prompt` when embedding this controller.
* At `speed=1` the reference rates are at most 0.23 m/s and 1.45 rad/s, with a nominal 0.22 s ramp. The ratio scales both rates. These are planned rates. Actual motion depends on tracking, contact and load.
* The adapter reads measured pose every 50 ms of simulation time. Velocity and acceleration feedforward, measured velocity damping and a bounded correction for small residual errors track the reference. Each action uses the H2 driver's cancellable recorded step. The tracker respects the remaining budget, the per-call limit of 150 steps, termination and truncation. IK still checks only the endpoint. A straight path can intersect an obstacle.
* The tracker compares progress along the lag direction for translation and rotation separately. Five consecutive slow samples outside the tracking limits can return `stalled` and pause movement for that Cell. Slow motion under contact can trigger this early return even if the previous servo would eventually reach the target. Check the measured outcome before retrying.
* Each motion yields one transition. The host trace adds `planned_steps` and `tracking` to the progress event. Each row contains the tick, position lag in metres, angular lag in radians and the two consecutive slow-sample counts. The existing `checks` rows continue to report the error to the final goal. Only the before and after observations enter transition memory.

This implementation adapts the motion planning and feedback ideas from HexaShell to H2. It uses the fixed-base, 20 Hz LIBERO Panda OSC_POSE configuration (normalized translation scale 0.05 m, rotation scale 0.5 rad, proportional gain 150 and critical damping). The controller does not access simulator object state, depth, segmentation, camera geometry or contact labels. Physical robots require their own command mapping, timing, gains and independent protection.

### Optional adaptive motion for M3

Enable `--adaptive-motion` for fresh RGB episodes on the LIBERO Panda. The additional pose controls below are independent of stationary gripper feedback. Planar and archived-stall experiments leave adaptive motion disabled.

```sh
python -m tools.run_rgb results/upper-adaptive --suite libero_goal_swap --task 3 --seed 7 \
  --max-episode-steps 300 --reset-steps-used 10 --memory-mode M3 --adaptive-motion
```

The four robot calls remain `observe`, `state`, `move` and `gripper`. The optional profile extends the move arguments and action receipts. A Cell can inspect feedback directly.

```python
t = robo.move(delta=[0.015, 0, 0], speed=0.5)
print(t.status, t.error_m, t.tolerance_m, t.blocked, t.holding, t.control_steps_left)
```

* Relative moves use a position tolerance of 20% of the requested translation, clipped to 2–12 mm. Absolute poses retain the 12 mm default. The angle tolerance remains 0.05 rad. A configured tighter host tolerance takes precedence.
* `speed` scales the native translation and rotation command limits by a factor from 0.1 to 1.0. Actual speed depends on the servo and load. `grip=1` starts closing and `grip=-1` starts opening on the first physical step. Omitting it keeps the last applied command. A zero-step move leaves the gripper unchanged. Use `gripper` for a stationary change.
* Before moving, a bounded numerical IK check uses the Panda joint limits, measured joints, grip site and hand orientation. It infers the fixed mounting transform from the first reading. An out-of-range endpoint (`unreachable`) or missing IK witness (`ik_unverified`) returns a zero-step transition. A verified endpoint provides no guarantee of path clearance, including for an object in the gripper.
* Every five steps the monitor compares pose errors with the best measured errors. Four low-progress windows permit a stall return. Net progress of at least 1.5 mm or 0.01 rad over the last 20 steps allows up to eight low-progress windows. The 150-step move cap, H2 planar limit, terminal stops and M3 pause after a stall remain in effect. `blocked` reports a stall or backend block. It does not identify a collision.
* `holding` estimates whether something is between the fingers from the last three gap readings of the current action. A stable gap of 4–70 mm under closing suggests an obstruction. A gap up to 3 mm under closing or at least 70 mm under opening suggests empty fingers. Other cases, a gap spread over 1 mm, or insufficient readings yield `None`. Check wrist images to confirm the intended object and the outcome of a lift.

The profile uses only proprioception and robot geometry. It does not consume object poses, contact labels, depth, or camera parameters. It is simulation-specific. Hardware adapters need their own kinematics, time-based progress thresholds, gripper calibration, controller limits and independent stop handling.

### Testing a feedback-loop suggestion

For a fresh interactive RGB task, `--encourage-loop` appends one sentence suggesting a short feedback loop in a Cell. It supplies no code or additional tools. Both arms can write loops. M3 still pauses further motion within a Cell after a stall.

```sh
for seed in 3 7 12 16 28 33; do
    python -m tools.run_rgb "results/drawer-${seed}-A" --suite libero_goal_swap --task 3 --seed "$seed" \
      --max-episode-steps 300 --reset-steps-used 10 --memory-mode M3
    python -m tools.run_rgb "results/drawer-${seed}-B" --suite libero_goal_swap --task 3 --seed "$seed" \
      --max-episode-steps 300 --reset-steps-used 10 --memory-mode M3 --encourage-loop
done
```

Use a LIBERO-PRO host with ten settling steps and verify matching reset states. Score task completion separately from drawer travel. Check the generated code and transitions for repeated moves conditioned on measured feedback. Sequential commands alone do not establish that the model used a feedback loop.

### Comparing history at the same stall

The upper-drawer diagnostic varies the information available when a fresh policy takes over an archived move. The A/B/C labels below apply only to this experiment. Each condition gets the same current wrist frame, measured robot state and motion feedback.

| View | Extra information at the handoff |
| --- | --- |
| A | None |
| B | The wrist image and state immediately before the move |
| C | Optional `read_history(ages)` tool for past wrist frames and measured records |

Age 1 means just before the interrupted move. Each higher age goes back one action. C can make up to three successful reads of one to three ages each. A failed request returns no images. The tool only has access to the recorded prefix. It is an experiment adapter and adds no robot command.

Run the offline diagnostic against a parent directory containing only upper-drawer M3 episode folders with `events.jsonl` and `wrist.png/`. It uses the existing H2 host, Codex CLI and model access. Each decision runs in isolation. The runner writes the shuffled plan, inputs, model choices, rejected requests and verified reads. Score the answers separately using held-out physical evidence. Accuracy on a classification question alone cannot establish a manipulation benefit.

```sh
python -m tools.evaluate_stalls results/drawer-archives results/decisions
```

For an online comparison, specify the same host reset settings, task, seed, horizon and a zero-based stalled transition ID from the source log. The following example assumes transition 3 stalled. Use a fresh output directory for each view.

```sh
python -m tools.run_rgb results/branch-a --suite libero_goal_swap --task 3 --seed 20 \
  --max-episode-steps 300 --reset-steps-used 10 --memory-mode M3 \
  --from-stall results/drawer-archives/upper20-M3 3 A
```

The runner replays numeric requests through the simulator, checking the measured endpoints, action status, control costs and held gripper command. Hosts that produce `settled-state.json` must reproduce the same reset record. Review `handoff.json` for the checks and remaining budget. The new policy starts with an empty Cell namespace and interaction memory. Prior chat and model-defined variables are excluded. All three branches use normal M3 feedback for subsequent actions. The clock restarts, while the prefix consumes its original control steps and Cell allowance. The full video includes the prefix. `events.jsonl` starts at the handoff and `prefix.jsonl` contains the replay.

### Policy surface

| Call | Result |
| --- | --- |
| `f = robo.observe("wrist")` or `robo.observe("agentview")` with dual RGB | Frame with `f.id`, `f.camera`, `f.rgb`, `f.time_s` and `f.state`, without displaying it |
| `robo.state()` | Current recorded end-effector pose, arm joints when available, finger positions, opening and episode flags |
| `robo.move(pose=[x,y,z])` or `robo.move(delta=[dx,dy,dz])` | Absolute target or offset in world metres. Append pitch and yaw for legacy control. [Six-value moves](docs/six-dof.md) use absolute pitch, yaw, roll for poses and a hand-frame rotation vector for deltas. |
| `robo.gripper(1)` or `robo.gripper(-1)` | Independent close or open command. Later moves hold the last issued command |
| `memory.read()`, `memory.read(i)`, `memory.read(frame=id)` | Last transition, indexed transition or original frame |
| `memory.search(frame=None, action=None, since=None, until=None)` | Transitions matching an endpoint, action and inclusive time interval in episode seconds |
| `look([id1,id2], crop=(r0,c0,r1,c1), zoom=2, marks=[(row,col)])` | Display selected frames. Optional crop excludes the bottom and right edges. Marks use source coordinates. Integer zoom is 1 through 8 |

```python
# In a later Cell, revisit the most recent action without moving the robot.
t = memory.read()
if t.after is not None:
    look([t.before, t.after])
    print(t.actual_delta, t.actual_rotation, t.steps, t.status)
    memory.model_state["last_checked_frame"] = t.after
```

A **transition** links immutable before/after observations to the request, resolved target, gripper command, measured translation, world rotation quaternion `xyzw`, change in opening and feedback. Frame and transition IDs are separate. Recorded steps are snapshot indices. Physical control steps come from the backend counter and are `None` when the host supplies no counter. Repeated reads at one recorded step reuse the RGB snapshot. Time uses a monotonic episode clock.

H2 checks planar travel and handles the servo. The binding checks finite targets and episode flags, and computes `reached` from measured position and any commanded angles (12 mm and 0.05 rad tolerances). A step limit alone cannot establish a collision. A gripper receipt reports command execution and opening change. Grasp stability needs separate evidence. `terminated` follows the benchmark predicate independently of reaching a pose or releasing an object. Controller errors propagate after a best-effort record. Missing feedback disables further motion. No physical robot safety certification is implied.

### Host integration

* For an existing cells host, call `bind_rgb(self)` once after initialization with the reset gripper command (open by default). The binding reads wrist RGB and proprioception by default. It inherits the host's persistent variables, Python restrictions, turn and episode budgets, and context management. A fresh toolkit and workspace isolate each episode. Use `memory.model_state` for model-written estimates and task progress.
* The launcher calls `libero_rgb.configure_depth` in the environment server and `install_recorder` before host boot. These hooks target the H2 RPent interfaces and run in separate, single-episode processes. The RGB-only recorder rejects unexpected depth buffers. Both profiles omit world-map generation. Only the simulator service starts.
* `libero_rgb.toolkit_for` records frames, actions and memory access in `events.jsonl`. Join frame state steps to `wrist.png/NN.png` or `agentview.png/NN.png` by camera. Each enabled camera supplies a 1024-pixel initial image. Cell observations use 256-pixel images, shown on demand. Native execution data remains in `calls.jsonl` and `result.json`. The host's evaluation video is separate from policy input.
* This mode targets the LIBERO Panda controller. Hardware-specific workspace limits, fault handling and validation remain the responsibility of a real robot adapter.

## Calibrated H2 integration

Install the package with `python -m pip install -e .`. In the experiment's H2 `ArmToolkit` subclass, call `bind_h2(self, allow_depth=False)` after the base Cell host initializes. Start the host in `cells` mode and describe the following Python calls in its prompt. The binding uses H2's on-demand image display and returns proprioception with `observe()`.

| Call | Result |
| --- | --- |
| `observe(camera="agentview")` | Recorded RGB, calibration, frame ID, simulation step and robot state |
| `pixel_to_3d(frame_id, pixel_rc, depth_m)` | XYZ from explicitly supplied optical-axis depth |
| `measure_depth(frame_id, pixel_rc)` | Depth at that recorded frame when the experimental condition permits it |
| `move(xyz, gripper=..., target_pitch=..., target_yaw=...)` | Existing H2 motion result, with coordinates in meters and angles in radians |
| `gripper(command)` | Existing H2 gripper result, with `-1` open and `1` closed |

Inspect captured images with `display(frame.rgb)`. Pixels are zero-based `(row, column)` in the displayed image. `memory["frames"]`, `memory["estimates"]` and `memory["actions"]` are available to later cells. `triangulate_views(frame_a, pixel_a, frame_b, pixel_b, target="name")` stores a successful estimate with its input frames and scene revision. Use `may_move_target=False` only for a planned camera motion that leaves the scene unchanged. Gripper operations and other moves advance the scene revision. Estimates from an older revision remain available as history.

## Offline group B on LIBERO-PRO 1.0

Freeze paired RGB images and calibration from a saved H2 archive. The preparation command writes model inputs and reference data to separate files. It uses archived depth to screen alternate-view visibility for scoring. Share only `manifest.json` and its RGB images with the model.

```sh
python -m tools.prepare_libero_pro /path/to/episodes annotations.json results/pairs
python -m simpleharness.replay results/pairs/manifest.json predictions.json results/pairs/references.json
```

The annotation list follows the archive schema with `id`, `task`, `seed`, `camera`, `step`, `target` and `pixel_rc`. Each prediction maps a case ID to two `(row, column)` pixels in manifest order. Use `null` for an unconfirmed correspondence. Ask for the same physical feature in both images, such as a seam intersection or a rigid corner. Reports include distance to the reference point, per-view correspondence error, ray angle, reprojection errors, and rejected cases. A small reprojection error can also occur for an incorrect correspondence along the epipolar line, so inspect per-view errors against annotated or projected reference points as well.

```json
{"case-1": [[122, 86], [147, 113]], "case-2": null}
```

The offline design uses A for single-view estimation, A+ for direct two-view estimation, and B for two-view correspondence followed by triangulation. For the planned 24 robot episodes, compare A, B, C and D on six shared layouts. C uses explicitly enabled depth and D chooses when to use it. Simulator depth is an idealized measurement reference. The previously identified F16 frame is a development diagnostic.

## Wrist-only online conditions

Use `simpleharness.online.toolkit_for(ArmToolkit, group, trace_path)` as the H2 Cell host class, attach the initial wrist image, and build the policy text with `simpleharness.online.prompt`. B and D can choose a free-space inspection pose using the same `move` call. The pose is selected during the episode. A and C localize from one wrist frame at a time. They can still observe again as manipulation progresses.

The host writes traces for observations, view-only movement, estimator choice and depth use. After the native episode finishes, call `score_trace(episode_dir)` together with the native success predicate. Its error compares the reported point with the archived surface at the model's selected pixel. This measures the accuracy of the 3D estimate at that anchor. Task success also depends on selecting the right object and executing the manipulation. `tools/summarize_online.py` checks matched initial states and wrist images before comparing groups.

Run local checks with `python -m unittest discover -s tests -v`.
