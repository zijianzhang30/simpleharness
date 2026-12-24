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
- The agent receives measured hand axes, up to five executed transitions with signed errors, and paired pre-stall images when they add new evidence. Visual comparisons are conditional on matching camera timestamps and transition IDs. The environment remains the only scorer.

## Paired diagnostic

Run `python -m experiments.libero_regression OLD_DIR SCREEN_DIR` with the original Astra scores and v3 screen directories. The selector checks seed 10, live model, skill setting, budgets, and exact settled-state hashes. It returns only tasks passed by v1 and failed by v3. Rerun each such case once. Do not pool these selected trials with the screen or use them to infer an overall success rate. Model transports and prompts changed between v1 and v3. A positive recovery result cannot isolate any individual mechanism.

Keep the 38-task screen and any ten-initial-state benchmark separate. More than 70 percent on 38 tasks requires 27 successes. A full 380-episode score above 70 percent requires at least 267 successes on a single frozen evaluation policy. No target success rate is established by offline tests.
