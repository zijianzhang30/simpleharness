"""Freeze synchronized camera pairs from an existing H2 LIBERO-PRO archive."""

import argparse
import json
from pathlib import Path
from shutil import copyfile

from simpleharness.perception.geometry import Camera
from simpleharness.adapters.libero.h2 import read_depth


def prepare(archive, labels, output, visibility_tolerance_m):
    model_inputs, references, excluded = [], {}, {}
    rgb = output / "rgb"
    rgb.mkdir(parents=True, exist_ok=False)
    for label in labels:
        name, camera, step, pixel = (label[k] for k in ("id", "camera", "step", "pixel_rc"))
        other = "wrist" if camera == "agentview" else "agentview"
        episode = archive / label["task"] / f"s{label['seed']}" / "gpt-6.2-sol" / "A"
        files = []
        frame_specs = []
        depths = []
        try:
            for index, view in enumerate((camera, other)):
                path = episode / f"{view}.png" / f"{step:02}.png"
                if not path.is_file():
                    raise FileNotFoundError(path)
                meta = json.loads((episode / f"{view}_metadata.json" / f"{step:02}.json").read_text())
                calibration = {key: meta[key] for key in ("intrinsic_K", "extrinsic_cam2world", "width", "height")}
                depths.append(read_depth(episode / f"{view}_depth.npz" / f"{step:02}.npz"))
                relative = Path("rgb") / f"{name}-{index}.png"
                files.append((path, output / relative))
                frame_specs.append({"camera": view, "image": str(relative), "calibration": calibration})
        except FileNotFoundError:
            excluded[name] = "missing_sync_pair"
            continue
        first, second = (Camera.from_h2(frame["calibration"]) for frame in frame_specs)
        if any(d.shape != (c.height, c.width) for d, c in zip(depths, (first, second), strict=True)):
            raise ValueError(f"unaligned depth in {name}")
        try:
            point = first.back_project(pixel, depths[0][tuple(pixel)])
            row, col, z = second.project(point)
            r, c = round(row), round(col)
            second.check_pixel((row, col))
            second.check_pixel((r, c))
        except ValueError:
            excluded[name] = "invalid_reference_or_outside_second_view"
            continue
        residual = float(depths[1][r, c]) - z
        if not abs(residual) <= visibility_tolerance_m:
            excluded[name] = "second_view_depth_mismatch"
            continue
        for source, destination in files:
            copyfile(source, destination)
        model_inputs.append({"id": name, "target": label["target"], "frames": frame_specs})
        references[name] = {"xyz": point, "pixels_rc": [pixel, [row, col]], "depth_residual_m": residual}
    for filename, document in (("manifest.json", model_inputs), ("references.json", references),
                               ("excluded.json", excluded)):
        (output / filename).write_text(json.dumps(document, indent=2, allow_nan=False) + "\n")
    return len(model_inputs), len(excluded)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Episode root, above per-task directories")
    parser.add_argument("annotations", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--visibility-tolerance-m", type=float, default=0.01)
    args = parser.parse_args()
    accepted, excluded = prepare(args.archive, json.loads(args.annotations.read_text()), args.output,
                                 args.visibility_tolerance_m)
    print(f"Archived pairs: {accepted} candidates, {excluded} excluded")


if __name__ == "__main__":
    main()
