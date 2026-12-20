# Experimental LIBERO motion planning

The Cell still calls `robo.move(pose=...)` or `robo.move(delta=...)`. Enable the experiment on the host by adding `--curobo /absolute/path/to/planner/python` to a calibrated `tools.run_rgb --paired-cells` run with aligned depth. The planner interpreter needs the ASPIRE cuRobo V2 provider and CUDA. The adapter calls that version's private service functions, including `_plan`. A generic cuRobo installation alone is insufficient. The planner runs in a separate process and uses a local socket pair. Install dependencies in the interpreter environment, since the worker uses isolated Python. Select the visible GPU before launching the host. No model calls are needed for planning.

This is opt-in and for simulation only. The normal servo remains the default. The base flag covers open-gripper free-space motion. The separate transport option below runs a paired Cell policy from reset through grasp and transport. Do not enable it in scored task batches yet.

## Contract

- Inputs are metres, radians and the existing world-frame tool poses. The host owns sensor timestamps, camera calibration, robot model, tool offset, control frequency and driver. The policy never selects joint indices or sends solver-specific requests.
- The paired host uses a fresh fixed RGB-D observation and its matching state. The planner unprojects observed surfaces, downsamples at 10 mm and transforms them into the Panda base frame. It uses no simulator object poses. The cuRobo provider carves robot points. Occlusion, calibration error and carving can leave obstacles unobserved.
- A local IK solution supplies a goal. The joint path is checked for bounds, finite values, endpoints and discontinuities. The LIBERO adapter slows and resamples it, then computes full tool poses for the OSC tracker. Its path can differ from the joint solution. A measured joint deviation above 0.10 rad during tracking stops the segment. This check does not certify collision-free execution.
- An unsupported combination, planning refusal or missing planner response produces a rejected move with zero steps. No straight-line fallback is sent. A new Cell can replan. Unexpected driver errors retain the existing fault handling. A successful move still requires measured endpoint feedback. `dry_run` remains an endpoint IK test only.
- The normal `--curobo` mode rejects explicit via points, gripper changes during motion, closed-gripper transport and a gap below the Panda open threshold before dispatch. The stand-alone gripper command still operates. An open gap alone cannot prove an empty hand.

## Lifted mug experiment

The separate [t9 fixture](../runs/curobo-cup/report.md) uses the ordinary OSC for approach, deliberate contact and lift. The simulation host then installs a PandaPlanner once with `lifted_cup=True`. Cells have no switch for this. The last executed action must have succeeded with holding feedback at the current frame. A rejected zero-step move can be retried in a later Cell. Opening the fingers returns subsequent requests to empty-hand planning.

For each closed-gripper move, `lifted_cup_scene` uses the aligned fixed-camera depth at 3 mm voxel resolution. It expects a downward hand gripping a side handle with the upright cup on the negative hand X side. It fits a circle near the observed rim, estimates the visible height and encloses a cylinder with three spheres. A fourth sphere approximates the handle. The estimator excludes the fitted cylinder, handle and approximate Panda hand volumes from the scene. Nearby obstacles outside these masks remain in the independent clearance check. This assumes a separated background. Hidden surfaces, cup tilt and slip can violate the assumptions, and masks may erase real obstacles.

The isolated worker builds the ASPIRE scene before attaching anything. For the pinned V2 `franka.yml`, the fixed link `attached_object` coincides with `panda_hand` and has four sphere slots. The host converts from the LIBERO grip site and adds 15 mm planning padding. The single-threaded worker updates the trajectory solver's attachment manager for the endpoint checks and joint solve, and resets it in a finally block. The provider still uses locked open finger geometry. Both the original and resampled paths must pass `check_payload` with a 10 mm margin. The tracker retains the joint deviation limit and stops on a 4 mm change in jaw gap. These checks do not measure forces, guarantee a rigid grasp or certify the executed sweep.

## Porting to R5

The pinned ASPIRE service accepts a Panda model here. The R5 needs a separate solver configuration with verified joint order, joint limits, collision geometry and tool frame, plus an R5 feedback driver. The simulator's 20 Hz OSC, hand offsets, thresholds and null-space behavior belong to the Panda adapter. The hardware adapter must validate its own trajectory timing and tracking, handle changes during planning using fresh measured state, and retain independent hardware protection. No R5 command path is enabled.

`check_payload` checks a supplied rigid sphere envelope against an obstacle point cloud offline. It assumes linear translation and shortest-arc rotation between samples. The envelope and obstacle cloud must be estimated independently, excluding points on the grasped object. A positive clearance check only describes the sampled scene. It does not establish grasp stability, model hidden geometry or search for a better grasp.

## Category-independent transport in LIBERO

The [multi-object fixture](../runs/curobo-object/report.md) installs the host planner with `lifted_object=True` after the ordinary grasp and lift sequence. This mode uses `simpleharness.payload.estimate_payload`. It requires the recorded, settled gripper close and a fresh observation at least 40 mm from that frame. The original cup fixture remains available for comparison. Neither mode changes the Cell API or the default controller.

The estimator compares two calibrated, fixed-camera depth maps at 3 mm voxel resolution. It masks the Panda palm and fingers, finds connected components near the grip and checks both motion in the world and agreement in the measured grip frame. A component needs a majority of displaced points and at least 60% local correspondence. After confirming an object, moving fragments at the finger boundary can contribute to its volume. The estimator rejects missing evidence, image clipping, and large gap changes. It removes only the selected samples and approximate hand mask from the independent scene check. The provider separately carves the robot.

The estimator partitions the observed points and grasp span into at most four groups, then fits enclosing spheres with 5 mm padding. Planning adds 15 mm and the independent sweep applies 10 mm to the fitted spheres. At every move the host reuses the latest successful closing frame and fits the current view again. Each solver request detaches in its cleanup path. Opening or closing again changes which grasp can be used. This is segment-level re-estimation, with the existing per-tick jaw and joint checks. It cannot reliably detect within-jaw rotation, infer unseen surfaces, or separate nearby objects that move together. No controller for contact, lift, placement or recovery is learned by this procedure.

### Optional wrist depth

The [paired replay and transport experiment](../runs/curobo-wrist/report.md) sets `lifted_object=True, wrist_fusion=True` on the simulation host. Both switches default to false. The host pairs fixed and wrist depth with the measured state at gripper close and immediately before each planned segment. The estimator tries the existing fixed view first. A successful fit uses exactly that geometry and logs zero `wrist_samples` in the `payload_envelope` event.

If fixed-view motion evidence is insufficient, the estimator checks the camera mount, intrinsics and depth freshness, then finds points stable within 6 mm in the grip frame across wrist views. To recover a component it requires both motion and wrist agreement for at least 20 points and 25% of the component. Motion can also be established when a corresponding point's former location is now observed clear by more than 9 mm along the fixed camera ray. Missing or occluded depth cannot establish that clearance. Stable wrist points within 35 mm of the selected fixed component can enlarge the fitted volume. Only the fixed camera supplies the independent obstacle cloud.

The same crop, grasp and trajectory gates apply. Wrist corroboration cannot resolve all finger boundaries, distinguish every co-moving object, or reconstruct hidden geometry. A fitted envelope can still fail the initial clearance check. Repeated-frame checks detect exact duplicates and do not guarantee sensor synchronization. This experiment uses calibrated LIBERO depth without SAM or simulator object labels.


## Live Cell transport

Use `--curobo-transport` together with `--curobo PLANNER_PYTHON` on a calibrated paired LIBERO host with both depth views and a wrist mount. In `tools.episode`, add `--live` to run the model. Without it, the host performs a setup check. The [experiment report](../runs/curobo-live/report.md) records the model, simulation and observed limitations.

The policy has the same Python and finish tools and the existing `robo` methods. Only the host selects a controller. The transport prompt describes the following restrictions.

1. Approach with the gripper open. The ordinary OSC controller also handles retreat and pushing with the gripper open. These motions have no cuRobo scene check.
2. Use a stationary close. The host requires a successful close with stable gap and holding feedback. A second close cannot reset the lift. The first move must be a single vertical translation of 60 to 200 mm with unchanged grip. A five-value absolute pose may repeat pitch and yaw within 0.02 rad of the measured angles, accounting for wraparound. A relative lift must leave both angles unchanged. This one lift uses OSC to establish the depth baseline. The policy must choose a clear lift.
3. Every later closed-gripper move needs a new planned trajectory. The host checks current holding, the closing frame, measured state, and current calibrated views. It disallows explicit via points and grip changes in motion. The planner projects known payload points at the IK goal into the fixed camera and rejects projected clipping. This cannot predict occlusion.
4. Each successfully tracked carry with holding feedback contributes its starting surface samples to the next fit. All samples remain in the grip frame for this grasp. The planner refits up to four spheres to the combined observations. History never carves the current obstacle cloud or replaces a failed current fit. A new gripper action clears the history. This assumes rigid attachment and can overestimate the volume if the object slips.
5. A refusal consumes zero control steps and pauses the Cell. The next paired observation includes the transition and its error. A failed swept clearance check reports a nearby obstacle point in world coordinates, a path sample and a conservative clearance bound. The model chooses the next goal. After an interrupted carry the model cannot resume using the old attachment. The controller does not automatically release the payload.

`events.jsonl` records `transport_route` before dispatch, `payload_envelope` and `motion_plan` for accepted plans, and the measured `transition` after each request. Route selection or a plan alone does not imply arrival. The environment's success flag is the task outcome.

The planner distinguishes a blocked start from a blocked goal. A different goal can help when the start is feasible. If the same measured start and scene fail the endpoint check, a new target alone cannot make that start feasible. The independent sweep reports a blocked start only when the measured clearance at its first sample already violates the margin. An interval bound can fail near sample zero even when the start itself passes. These diagnostics never trigger an automatic release or a retry with collision checking disabled.

The [paired seed-10 evaluation](../runs/curobo-score/report.md) uses a frozen snapshot from before the five-value lift compatibility change and the more specific refusal messages.

### Large downward turns

The [turn and transport comparison](../runs/curobo-turn/report.md) replays recorded Cell goals in LIBERO with planning off and on. Only the opt-in transport planner enables segmented turns. A five-value carrying request qualifies when the measured approach is within 0.05 rad of downward, the requested pitch is zero, and the wrapped heading change exceeds 90°. Three-value translations, explicitly oriented six-value poses and smaller turns retain their existing planning paths. An absolute first lift can correct up to 3 mm of planar error from closing the gripper. Relative first lifts must remain vertical.

The planner holds the previously unspecified tilt upright at the intermediate targets. Near a half turn, it uses the measured seventh joint and its limits to choose the winding direction. It checks the full upright goal and path before dispatch. Each leg then interpolates XYZ and yaw in increments of at most 0.8 rad, solves from measured joints, and passes the usual collision and sweep checks. The subgoals constrain orientation at the stops. They do not guarantee perfectly vertical orientation along the path.

The whole move uses one scene and one payload, as in the original single-plan controller. This avoids reclassifying a temporarily occluded part of the payload as a new obstacle inside the move. It assumes a stationary scene and rigid grasp. The controller checks the original jaw baseline throughout, requires holding at intermediate stops and shares the move's step budget across all legs including settling. Later solves use the remaining budget. If replanning fails after motion, the Cell receives a stalled move with consumed steps. The model cannot continue on that attachment. The next separate move always requires a new depth estimate.

In a segmented move the motion_plan event labels its tick count as first_leg. The progress event has turn_legs with actual step offsets, durations and reference lengths. Its tracking and checks describe the final attempted leg. The transition records the original Cell request, total steps and final measured error.

### Retraction after extension

On the opt-in transport path only, a loaded XYZ translation that starts with Panda joint four above −1.3 rad and ends with that angle decreasing uses a slower reference and a correction for coupling between the OSC's translation and rotation channels. Each separate request is checked against its measured starting posture. The heading change itself, empty-hand servo and first lift keep their previous controllers.

The schedule uses at most half the nominal reference speed and checks the remaining tick budget before dispatch. The correction uses the planned Jacobian in world axes and a regularized diagonal inertia approximation. It preserves the requested command limits, the 0.10 rad joint tracking stop and the 4 mm jaw stop. The angle cutoff and inertia approximation are experimental Panda settings. They have only been checked on [three replays of one simulated grasp](../runs/curobo-score/retraction.md). A successful replay cannot certify collision freedom, task success or hardware readiness.
