# SimpleHarness

SimpleHarness adds calibrated RGB localization to an existing H2 Python Cell host. The host keeps its LIBERO-PRO controller and episode lifecycle. Each episode has its own observation history, target estimates and action log.

## H2 integration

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

Run local checks with `python -m unittest discover -s tests -v`.
