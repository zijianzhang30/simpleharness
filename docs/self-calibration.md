# Automatic calibration for a fixed RGB camera

This experimental host utility uses the existing four robot calls. It estimates a camera from measured Panda poses and stationary finger motion. It needs NumPy, a fixed agentview, open/closed RGB pairs, and a quiet background. The model assumes a pinhole camera with a centred principal point, equal pixel focal lengths, no skew and negligible distortion. No depth, camera metadata, segmentation, or model calls enter the fit.

## Offline replay

Run from the repository root with NumPy installed. The input folder contains `rgb.npz` with a uint8 array named `rgb` in (N, 2, H, W, 3) order, open then closed, and `states_calib.json` with N objects. Each object has a boolean `train`, a `before` state and an `after` state. Use the RGB observation state fields `step`, `eef_pos`, `eef_quat` (xyzw), `gripper_opening`, `terminated` and `truncated`. Positions and openings are in metres. All pairs must come from the same fixed rig.

```sh
python -m tools.calibrate_rgb data/fit --cache camera.json --rig panda-agentview
python -m tools.calibrate_rgb data/verify --cache camera.json --rig panda-agentview
```

The second folder should have new observations. Replaying old frames can test software but cannot verify a physical camera today. The separate example archive includes both sets, the archived pixel selections and the endpoint logs.

## In a dedicated LIBERO calibration episode

Use a simulated empty Panda with H2 M3 trajectory motion, monitored gripper, dual RGB enabled, depth off and segment gating off. Use a separate setup budget. Empty finger closure is expected in calibration. The existing task runtime pauses after an empty grasp when segment gating is enabled. The caller supplies clear simulation paths. Verify the order fit → checks for the first run and checks → fit for a stale cache. The helper aborts on an interrupted motion, unexpected gap, unstable measurement or failed fit.

```python
from tools.calibrate_rgb import calibrate_libero
from simpleharness.self_calibration import on_plane

result = calibrate_libero(robo, fit_poses, check_poses,
                          cache="camera.json", rig="panda-agentview")
xyz = on_plane(result.camera, (row, col), height_m=known_z)
```

The collector was exercised in the LIBERO simulator. Never replay the sample paths on hardware. A hardware port needs its own validated motion envelope, gripper limits, empty-hand procedure, synchronized RGB and measured poses. No motion occurs when importing the module or running the offline CLI.

## Checks and limits

* The current detector was developed on 256 × 256 Panda images. It uses dense pixel differences and a trimmed bounding box. It rejects arm drift above 2 mm or 1 degree, weak changes, clipped regions and inconsistent frames. The visual midpoint can differ systematically from the reported grasp point.
* Fit at least 10 poses with good 3D spread and reserve at least 4 distinct, non-coplanar poses for validation. A linear camera estimate initializes a robust reprojection fit. Quality checks require median reprojection error at most 2 pixels and maximum at most 3 pixels on the check set. These are experimental thresholds. Small pixel residuals alone cannot certify physical accuracy.
* Cache entries are keyed by rig, camera name, image shape and model version. Fresh checks run before reuse. Rejected caches require a new fit, and replacement happens only after validation. Repeat the checks after changing camera placement, zoom, image processing or robot base.
* A pixel defines a ray. `on_plane` needs the actual height of the selected physical point in the robot frame. The tabletop height only works for a point on the tabletop. A second calibrated view with parallax and the same physical feature can instead use the existing `triangulate` function. Wrist-camera calibration, unknown-height localization, full pose estimation and grasping are outside this test.

## Fixed agentview with RGB-D

For the LIBERO host add `--agentview-fit data/fit --agentview-checks data/verify` to a fresh `python -m tools.run_rgb` invocation. These options enable dual RGB, aligned depth and `pixel_to_3d`. Use captures from the current rig. Include `--agentview-intrinsics data/intrinsics.json` to hold the rectified RGB 3×3 matrix fixed. Omit it to infer the focal length. A failed fit stops startup. The legacy `--pixel-to-3d` by itself continues to use simulator poses.

```python
frame = robo.observe("agentview")
surface = robo.pixel_to_3d(frame.id, (row, col))
```

With the fixed calibration alone, only agentview supports XYZ. Wrist XYZ queries raise an error unless the optional wrist mount is provided. For positive finite optical depth z in metres aligned to the saved RGB, the camera point is z times the inverse intrinsic matrix times (column, row, 1). Rotate the result with camera_to_world and add its translation to obtain the visible surface in the controller's frame. Missing depth returns None. A finite measurement can still be on the background, particularly at silhouettes and gaps. Object centres, grasp offsets, approach orientations and IK remain separate.

## Optional wrist mount from paired RGB-D recordings

Use the same fixed global camera for the entire recording. The wrist camera needs rectified intrinsics for the recorded resolution. Both cameras need registered optical depth in metres. Provide simultaneous RGB-D pairs and the hand pose at exposure. In this LIBERO adapter, position is the grasp site, and the xyzw quaternion represents the hand body. Use this convention during both fitting and inference.

Offline matching uses OpenCV with SIFT. The runtime reads a saved rigid transform using NumPy. Each observation below has a unique string ID and two pairs of arrays, each containing uint8 RGB and aligned optical depth. No camera-to-world labels enter the wrist fit.

```python
from simpleharness.wrist_calibration import calibrate_wrist

samples = ((r.id, r.eef_pos, r.eef_quat, (r.global_rgb, r.global_z),
            (r.wrist_rgb, r.wrist_z)) for r in synchronized_frames)
fit = calibrate_wrist(global_camera, wrist_K, samples)
fit.mount.save("mount.json", rig="libero-panda")
```

Mutually matched RootSIFT features give tentative 3D correspondences. The fixed camera's observations are transformed to the measured hand frame before robust rigid registration. Weak support, insufficient pose diversity or a nearly collinear fit raises an exception. These checks cannot catch a systematic calibration bias. Check the saved transform on separate observations before reuse.

For a fresh LIBERO episode, add `--wrist-mount mount.json --wrist-rig libero-panda` to the fixed global options above. Each wrist frame stores its own pose. The runtime uses the original exposure even when the arm has moved since capture. The model can then use `robo.pixel_to_3d(frame.id, (row, col))` for either camera. This path uses the simulator's clipping planes for metric depth only. It does not fall back to simulator poses.

The ID checks the operator-supplied configuration name. It cannot detect physical changes. Refit after remounting the wrist camera, changing intrinsics, or redefining the hand frame. Recalibrate the global camera whenever its viewpoint changes. This is an offline simulation trial with ideal depth. Hardware performance is unverified.
