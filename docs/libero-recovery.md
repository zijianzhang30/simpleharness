# LIBERO-Pro validation and recovery

| Ref | Purpose |
|---|---|
| `libero-v1` | Reconstructed December 17 paired Cells code. The 53 Python files match the archived manifest. |
| `harness-v2` | December 23 shared no-skill freeze. |
| `libero-v3` | December 24 LIBERO-10 screen, no skills, review and contact options enabled. |
| `libero-recovery` | Candidate adapter on top of v3. An opt-in setting enables fine motion and paired stall feedback. |

The December 20 RoboTwin and LLM4Robot reports refer to several experimental runs. Commit 48f6c7e contains related code. A matching prompt or a current copy of the controller cannot establish the historical source version of every episode.

## Candidate

Run with `--shared-harness --adaptive-motion --motion-diagnostics --review-actions --contact-motion --precision-motion` on the calibrated dual RGB-D setup. Without the last flag the added controller features remain disabled. The existing gripper convention is 0 closed, 1 open. The historical gripper commands have different semantics. Do not replay old Python Cells verbatim.

- Request `robo.move(delta=[dx, dy, dz], speed=.5)` for small world-frame offsets. The optional last three elements are a hand-frame rotation vector. Relative actions retain the original controller's 2–12 mm tolerance rule.
- Use `robo.move(pose=[x,y,z,pitch,yaw], via=[...])` for absolute motion, optionally adding roll. Intermediate points match the endpoint dimension. For a WXYZ rotation use `robo.move('arm', xyz, rot)`. Preview checks kinematics and nominal timing. Verify clearance visually.
- With calibrated RGB-D and SciPy, a direct transfer preview after a measured lift can also return `p.carry`. A `visible_conflict` identifies a surface near the swept payload. The check includes the shortest tool rotation of a six-value pose. When the preview supplies `lift_xyz`, preview the lift, then take a fresh observation before previewing the raised transfer to `raised_target_xyz` or `raised_pose`. If the grip has settled since closing, the recheck can match a previously verified payload against new depth after a short vertical lift. Check the placement approach separately. `p.ok` reports the existing kinematic and step checks. The payload check covers visible surfaces and can return `insufficient_evidence` when the object is occluded.
- Add `--protect-placements` to let the planner mark an already placed object using `robo.protect(camera, box, z_band)`. Use a tight current crop and a world height band above the support. The guard checks the Panda hand's nominal sweep against the marked depth samples and rejects substantial new overlap before preview or execution consumes any control steps. Use separate XYZ or six-value moves while a region is marked. Call `robo.unprotect(id)` before intentionally moving the object or after inspecting evidence that it has moved. The guard estimates hand clearance against visible geometry. Verify the held object, other robot links and occluded surfaces separately.
- The agent receives measured hand axes, up to five executed transitions with signed errors, and paired pre-stall images when they add new evidence. Visual comparisons are conditional on matching camera timestamps and transition IDs. The environment remains the only scorer.

## Paired diagnostic

For the microwave task `libero_10_task_t9`, script-only replays reproduced the original grasp and transfer at initial states 10 and 12. Both original paths disturbed the adjacent mug. The preview suggested raising the payload by 30 mm and 50 mm respectively before translating. Both raised paths preserved the grasp and left the adjacent mug upright. The transfers required six and four extra control steps respectively. These replays ended after the transfer, before insertion and door closure.

The fixed-attitude preview scored 3/10 against 4/10 on the previous policy at the same initial states. One native failure changed to success and two successes changed to failure. The model obtained 25 payload previews and executed five raised-path legs shown in the receipts. During the microwave episode, the model translated and rotated in one move. The original preview did not cover that rotation. A subsequent scripted replay used the rotation-aware preview and raised the mug by the suggested 40 mm. It reached the raised pose in eight extra steps, held the mug, and left the adjacent mug upright. Full-task success for the rotation-aware version remains unmeasured.

The later four-episode rotation-aware comparison tied the original policy at 2/4. At initial state 12 it solved the microwave task in 504 steps, while the red-mug placement failed. In the red-mug trace, the mug was upright before a low correction of the adjacent pudding box tipped it. A scripted replay with the mug marked rejected that exact correction at step 491 without consuming a step. An earlier raised route left the mug upright and released the box beside it at step 457, with native success still false. Both scripted replays use a known failing case and are excluded from model accuracy.

Run `python -m experiments.libero_regression OLD_DIR SCREEN_DIR` with the original Astra scores and v3 screen directories. The selector checks seed 10, live model, skill setting, budgets, and exact settled-state hashes. It returns only tasks passed by v1 and failed by v3. Rerun each such case once. Do not pool these selected trials with the screen or use them to infer an overall success rate. Model transports and prompts changed between v1 and v3. A positive recovery result cannot isolate any individual mechanism.

Keep the 38-task screen and any ten-initial-state benchmark separate. More than 70 percent on 38 tasks requires 27 successes. A full 380-episode score above 70 percent requires at least 267 successes on a single frozen evaluation policy. No target success rate is established by offline tests.

## No Skill controller revision

On branch `libero-noskill-control`, use the same shared, adaptive, reviewed,
contact and precision flags listed above. Keep the initial states, cameras,
native success predicate and budgets fixed. The precision digest covers the
episode-local review helpers. Keep the previous recovery run separate from
this revision.

- A single XYZ translation shorter than 60 mm without rotation or waypoints
  uses the native delta tolerance. Preview and execution share the same
  measured start. Oversized planar legs are rejected before actuation. A
  suggested midpoint still needs clearance checks.
- Compare the requested direction with measured residual motion. After
  sustained translation lag with at least 2 mm of regression, or repeated
  stalls with less than 5 mm of progress on the latest move, block a direct
  retry in the same direction. A retreat remains a planner decision.
- At a finish request, compare the current views to the initial fixed image
  and, when available, the fixed view before the latest measured opening.
  `robo.measure(camera, box, z_band=None)` returns statistics of visible depth
  samples in the current frame. A measurement does not establish success.
  If the planner repeats FINISH without new measurements, allow one extra
  inspection prompt per episode when at least three replies including the
  current one and 20 control steps remain. All turns use the original budget.

The helpers in `simpleharness/feedback/execution_review.py` have no simulator
dependencies. Other platforms must provide their own hand measurements,
synchronized views and action guards. The RoboTwin and LLM4Robot adapters
are unchanged. No cross-episode data or stored skills are provided to the agent.
