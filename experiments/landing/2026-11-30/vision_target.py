"""Estimate pad-relative position from the historical downward RGB camera."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import label
from scipy.spatial.transform import Rotation


# Habitat world vectors to the simulator's east-north-up convention.
HABITAT_TO_ENU = np.array([[0., 0., -1.], [-1., 0., 0.], [0., 1., 0.]])


@dataclass(frozen=True)
class PadDetection:
    offset_xy: np.ndarray | None
    area_pixels: int
    touches_border: bool


@dataclass(frozen=True)
class CameraCalibration:
    height: int
    width: int
    projection_xy: np.ndarray
    camera_to_body: np.ndarray
    body_offset: np.ndarray

    @classmethod
    def from_sensor(cls, sensor):
        height, width = (int(x) for x in sensor.specification().resolution)
        transform = np.asarray(sensor.node.transformation, dtype=float)
        projection = np.asarray(sensor.render_camera.projection_matrix, dtype=float)
        if transform.shape != (4, 4) or projection.shape != (4, 4):
            raise ValueError("Expected homogeneous camera matrices")
        if not np.allclose(projection[[0, 1], 2], 0.):
            raise ValueError("Expected a centered pinhole camera")
        return cls(height, width, projection.diagonal()[:2],
                   HABITAT_TO_ENU @ transform[:3, :3], HABITAT_TO_ENU @ transform[:3, 3])

    def back_project(self, row_col, altitude, rotation, plane_height):
        """Project pixel centers onto the pad plane, relative to the vehicle."""
        row, col = np.asarray(row_col).T
        ndc_x = 2 * (col + .5) / self.width - 1
        ndc_y = 1 - 2 * (row + .5) / self.height
        rays = np.stack((ndc_x / self.projection_xy[0], ndc_y / self.projection_xy[1],
                         -np.ones_like(ndc_x)), axis=-1)
        world_rays = rays @ (rotation @ self.camera_to_body).T
        origin = rotation @ self.body_offset
        clearance = altitude + origin[2] - plane_height
        if clearance <= 0 or np.any(world_rays[:, 2] >= -1.e-5):
            return None
        return origin[:2] - clearance * world_rays[:, :2] / world_rays[:, 2, None]

    def detect(self, rgb, altitude, rotation, plane_height, *, search_components=False):
        if rgb.shape != (3, self.height, self.width):
            raise ValueError(f"Expected a CHW RGB frame, got {rgb.shape}")
        components, count = label(rgb.sum(axis=0, dtype=np.uint16) < 210)
        if not count:
            return PadDetection(None, 0, False)
        areas = np.bincount(components.ravel())[1:]
        index = int(areas.argmax())
        detection, _ = self._measure_component(components == index + 1, altitude, rotation, plane_height)
        if detection.offset_xy is not None or not search_components or altitude - plane_height < .55:
            return detection

        # A cut-off shadow or piece of furniture can dominate the mask at acquisition.
        # Rank smaller candidates by their measured agreement with the known half-meter square.
        candidates = []
        for other in np.flatnonzero(areas >= 5):
            if other != index:
                candidate, size = self._measure_component(
                    components == other + 1, altitude, rotation, plane_height, square=True
                )
                if candidate.offset_xy is not None:
                    candidates.append((np.linalg.norm(size - .50), candidate))
        return min(candidates, key=lambda row: row[0])[1] if candidates else detection

    def _measure_component(self, mask, altitude, rotation, plane_height, square=False):
        rows, cols = np.nonzero(mask)
        area = len(rows)
        border = bool(rows.min() == 0 or rows.max() == self.height - 1
                      or cols.min() == 0 or cols.max() == self.width - 1)
        if area < 5 or border:
            return PadDetection(None, area, border), None
        if square and area < .57 * (rows.max() - rows.min() + 1) * (cols.max() - cols.min() + 1):
            return PadDetection(None, area, False), None
        points = self.back_project(np.column_stack((rows, cols)), altitude, rotation, plane_height)
        if points is None:
            return PadDetection(None, area, False), None
        lower, upper = points.min(axis=0), points.max(axis=0)
        size = upper - lower
        minimum, maximum = (.36, .65) if square else (.32, .68)
        if np.any(size < minimum) or np.any(size > maximum):
            return PadDetection(None, area, False), None
        return PadDetection((lower + upper) / 2, area, False), size


def rotation_from_state(state):
    """Historical state order is xyz, quaternion wxyz, velocity, body rates."""
    return Rotation.from_quat(state[..., [4, 5, 6, 3]]).as_matrix()


class RelativePadTracker:
    """Propagate the last metric observation through clipped close-up frames."""

    def __init__(self, camera, plane_height, dt, max_age=3.):
        self.camera = camera
        self.plane_height = plane_height
        self.dt = dt
        self.max_age = max_age
        self.reset()

    def reset(self):
        self.offset_xy = None
        self.velocity_xy = None
        self.age = float("inf")

    def update(self, rgb, state, rotation):
        velocity = np.array(state[7:9], dtype=float, copy=True)
        if self.offset_xy is not None:
            self.offset_xy = self.offset_xy - self.dt * (velocity + self.velocity_xy) / 2
            self.age += self.dt
        self.velocity_xy = velocity
        detection = self.camera.detect(rgb, state[2], rotation, self.plane_height,
                                       search_components=self.age > self.max_age)
        if detection.offset_xy is not None:
            self.offset_xy = detection.offset_xy.copy()
            self.age = 0.
        return detection, None if self.age > self.max_age else self.offset_xy
