"""Score B-group pixel correspondences against held-back 3-D references."""

import argparse
from dataclasses import asdict
import json
from math import dist, isfinite
from pathlib import Path
from statistics import median

from simpleharness.perception.geometry import Camera, triangulate


def read(path):
    return json.loads(Path(path).read_text())


def score(cases, predictions, references, *, tolerance_cm=None):
    if tolerance_cm is not None and (not isfinite(tolerance_cm) or tolerance_cm <= 0):
        raise ValueError("tolerance_cm must be positive and finite")
    rows = []
    for case in cases:
        name = case["id"]
        reference = references[name]
        pixels = predictions.get(name)
        if pixels is None:
            rows.append({"id": name, "reason": "missing_correspondence", "xyz_error_cm": None})
            continue
        if not isinstance(pixels, (list, tuple)) or len(pixels) != 2:
            rows.append({"id": name, "reason": "invalid_correspondence", "xyz_error_cm": None})
            continue
        if any(pixel is None for pixel in pixels):
            rows.append({"id": name, "reason": "missing_correspondence", "xyz_error_cm": None})
            continue
        first, second = (Camera.from_h2(frame["calibration"]) for frame in case["frames"])
        try:
            pixels = (first.check_pixel(pixels[0]), second.check_pixel(pixels[1]))
            result = triangulate(first, pixels[0], second, pixels[1])
        except (TypeError, ValueError):
            rows.append({"id": name, "reason": "invalid_correspondence", "xyz_error_cm": None})
            continue
        error = None if result.xyz is None else 100 * dist(result.xyz, reference["xyz"])
        rows.append({"id": name, **asdict(result), "pixels_rc": pixels, "xyz_error_cm": error,
                     "correspondence_errors_px": [dist(p, q) for p, q in zip(pixels, reference["pixels_rc"], strict=True)]})
    errors = [row["xyz_error_cm"] for row in rows if row["xyz_error_cm"] is not None]
    summary = {"cases": len(rows), "accepted": len(errors), "needs_observation": len(rows) - len(errors),
               "median_accepted_xyz_error_cm": median(errors) if errors else None,
               "max_accepted_xyz_error_cm": max(errors) if errors else None}
    if tolerance_cm is not None:
        summary.update(tolerance_cm=tolerance_cm, within_tolerance=sum(x <= tolerance_cm for x in errors))
    return {"summary": summary, "cases": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("references", type=Path)
    parser.add_argument("--tolerance-cm", type=float)
    args = parser.parse_args()
    print(json.dumps(score(read(args.manifest), read(args.predictions), read(args.references),
                           tolerance_cm=args.tolerance_cm), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
