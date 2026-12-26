# LIBERO-Pro 1.0 evaluation

The [HexaShell no-skill validation table](https://github.com/HexaFuture/HexaShell/blob/main/docs/more_results.md#liberopro) is the reference for the task set and comparison. The model and vision interfaces can differ. Report them with any comparison.

| Suite | Variants with initial states | Control steps | Reference successes |
|---|---:|---:|---:|
| Spatial | 38 | 220 | 326/380 |
| Object | 40 | 280 | 328/400 |
| Goal | 40 | 300 | 306/400 |
| LIBERO-10 | 38 | 520 | 262/380 |
| Total | 156 | | 1,222/1,560 |

Use validation indices 10 through 19, 10 settling steps, up to 40 model replies and 7,200 seconds per episode. Each episode has one native result. Keep failures even when an instruction seems inconsistent with the environment. An improvement over the published count requires at least 1,223 successes. The 30 targeted development trials and a one-index screen can only provide diagnostic evidence. Some validation states have been used for development.

## Auditing a run

1. Build the registry with `experiments.libero_validation.manifest(root, task_map)`. Use the installed BDDL instruction and state files. Check the initial state count against the installed release before dispatch.
2. Record one policy revision, environment and launch configuration. In the Fast campaign, use GPT-6-Astra high with confirmed priority service, initial high-resolution RGB, two calibrated RGB-D views and no task skills. Check that simulation startup and live reset agree before calling the model.
3. Audit each receipt against its launch settings, native termination, recorded transition counts, image checks and commit. Pass the verified sequence of `(key, result)` pairs to `experiments.libero_validation.score`. A dictionary built before duplicate validation can discard repeated attempts. The scorer refuses duplicates, mixed profiles and incorrect per-suite budgets. Only a complete roster yields a comparison verdict.

## Offline motion review

Run `python -m experiments.libero_joint_review runs/<batch>` on completed episodes. The script makes no model calls and does not change the policy or scores.

For each supported straight move, start at the pre-action joint measurements and integrate a damped Jacobian inverse along the requested displacement and shortest rotation. A three-value command assumes constant hand orientation. The first predicted joint crossing raises a warning in the offline review. The estimate ignores contacts, controller dynamics, and alternative IK branches. It cannot establish collision clearance or justify blocking execution. The report tracks how many flagged actions reached their targets and how many stalled. A stall can include useful displacement.

## Paired development run

The 10 selected LIBERO-10 variants used validation indices 10, 11 and 12. The object group included tasks 1, 3, 5, 6 and 8. The task group included 1, 3, 6, 8 and 9. Scores below are from separate runs at fixed initial states.

| Revision | Native successes | Failures ending with FINISH | Of those, at least 100 steps left | Stalled actions |
|---|---:|---:|---:|---:|
| d3c2cdb | 8/30 | 20 | 11 | 142 |
| f38813d | 12/30 | 13 | 2 | 132 |

Four episodes changed from failure to success and zero changed from success to failure. The newer run included updated finish guidance, a high-resolution reset view and Fast service. The experiment cannot isolate the contribution of each change. Targeted selection prevents direct extrapolation to the full validation average.

The offline joint review flagged 32 of 540 executed straight movements in the newer run. Of those, 28 stalled and four reached their goals. This covers 28 of 132 stalled actions. A separate historical 20-episode screen yielded only one stall among three flagged actions. Both runs predate the review, which never changed an action.
