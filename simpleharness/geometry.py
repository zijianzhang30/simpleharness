"""Calibrated geometry for zero-based (row, column) pixels and meters."""

from dataclasses import dataclass
from math import hypot, isfinite

import numpy as np


@dataclass(frozen=True)
class Camera:
    intrinsics: np.ndarray
    camera_to_world: np.ndarray
    width: int
    height: int
    mirror_columns: bool = False

    def __post_init__(self):
        k = np.array(self.intrinsics, dtype=float, copy=True)
        transform = np.array(self.camera_to_world, dtype=float, copy=True)
        if k.shape != (3, 3) or transform.shape != (4, 4):
            raise ValueError("expected a 3×3 intrinsic matrix and a 4×4 camera pose")
        if not np.isfinite(k).all() or not np.isfinite(transform).all():
            raise ValueError("camera calibration must be finite")
        if min(self.width, self.height, k[0, 0], k[1, 1]) <= 0 or not np.allclose(k[2], (0, 0, 1)):
            raise ValueError("invalid pinhole intrinsics or image dimensions")
        rotation = transform[:3, :3]
        if (not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5)
                or not np.isclose(np.linalg.det(rotation), 1, atol=1e-5)
                or not np.allclose(transform[3], (0, 0, 0, 1))):
            raise ValueError("camera pose must be a rigid transform")
        k.setflags(write=False)
        transform.setflags(write=False)
        object.__setattr__(self, "intrinsics", k)
        object.__setattr__(self, "camera_to_world", transform)

    @classmethod
    def from_h2(cls, metadata):
        return cls(metadata["intrinsic_K"], metadata["extrinsic_cam2world"],
                   metadata["width"], metadata["height"])

    def check_pixel(self, pixel):
        row, col = map(float, pixel)
        if not (0 <= row < self.height and 0 <= col < self.width):
            raise ValueError("pixel is outside its source image")
        return row, col

    @property
    def raster_intrinsics(self):
        """Project to displayed pixels while preserving the physical camera calibration."""
        if not self.mirror_columns:
            return self.intrinsics
        reflect = np.array([[-1, 0, self.width - 1], [0, 1, 0], [0, 0, 1]])
        return reflect @ self.intrinsics

    def ray(self, pixel):
        row, col = self.check_pixel(pixel)
        return np.linalg.solve(self.raster_intrinsics, (col, row, 1))

    def back_project(self, pixel, depth_m):
        depth_m = float(depth_m)
        if not isfinite(depth_m) or depth_m <= 0:
            raise ValueError("optical depth must be positive and finite")
        point = self.camera_to_world @ np.r_[self.ray(pixel) * depth_m, 1]
        return tuple(point[:3].tolist())

    def project(self, xyz):
        point = np.linalg.solve(self.camera_to_world, np.r_[xyz, 1])[:3]
        if point[2] <= 0:
            raise ValueError("point is behind the camera")
        image = self.raster_intrinsics @ point
        return float(image[1] / image[2]), float(image[0] / image[2]), float(point[2])


@dataclass(frozen=True)
class Triangulation:
    xyz: tuple[float, float, float] | None
    angle_deg: float
    reprojection_errors_px: tuple[float, float] | None = None
    ray_gap_m: float | None = None
    reason: str | None = None


def triangulate(first, pixel_a, second, pixel_b, *, min_angle_deg=3.0, max_reprojection_px=3.0):
    """Intersect calibrated rays, returning a reason when another view is needed."""
    if not 0 < min_angle_deg < 90 or not isfinite(max_reprojection_px) or max_reprojection_px <= 0:
        raise ValueError("invalid triangulation thresholds")
    origin_a = first.camera_to_world[:3, 3]
    origin_b = second.camera_to_world[:3, 3]
    ray_a = first.camera_to_world[:3, :3] @ first.ray(pixel_a)
    ray_b = second.camera_to_world[:3, :3] @ second.ray(pixel_b)
    ray_a /= np.linalg.norm(ray_a)
    ray_b /= np.linalg.norm(ray_b)
    angle = float(np.degrees(np.arctan2(np.linalg.norm(np.cross(ray_a, ray_b)), abs(ray_a @ ray_b))))
    if np.linalg.norm(origin_b - origin_a) <= 1e-9 or angle < min_angle_deg:
        return Triangulation(None, angle, reason="insufficient_parallax")

    distances, *_ = np.linalg.lstsq(np.column_stack((ray_a, -ray_b)), origin_b - origin_a, rcond=None)
    point_a = origin_a + distances[0] * ray_a
    point_b = origin_b + distances[1] * ray_b
    gap = float(np.linalg.norm(point_a - point_b))
    midpoint = (point_a + point_b) / 2
    if np.any(distances <= 0) or any(
        (midpoint - cam.camera_to_world[:3, 3]) @ cam.camera_to_world[:3, 2] <= 0
        for cam in (first, second)
    ):
        return Triangulation(None, angle, ray_gap_m=gap, reason="behind_camera")

    errors = tuple(hypot(*(np.asarray(cam.project(midpoint)[:2]) - pixel))
                   for cam, pixel in ((first, pixel_a), (second, pixel_b)))
    if max(errors) > max_reprojection_px:
        return Triangulation(None, angle, errors, gap, "high_reprojection_error")
    return Triangulation(tuple(midpoint.tolist()), angle, errors, gap)
