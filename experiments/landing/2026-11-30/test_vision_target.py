import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from vision_target import CameraCalibration, RelativePadTracker, rotation_from_state


class VisionTargetTests(unittest.TestCase):
    def setUp(self):
        self.camera = CameraCalibration(64, 64, np.ones(2), np.eye(3), np.array([.2, 0., 0.]))
        self.rgb = np.full((3, 64, 64), 255, dtype=np.uint8)
        self.rgb[:, 29:45, 24:40] = 0

    def test_detects_metric_offset_and_accounts_for_yaw(self):
        yaw = Rotation.from_euler("z", 90, degrees=True)
        state = np.zeros(13)
        state[3:7] = np.roll(yaw.as_quat(), 1)
        detection = self.camera.detect(self.rgb, 1., rotation_from_state(state), 0.)
        self.assertEqual(detection.area_pixels, 256)
        np.testing.assert_allclose(detection.offset_xy, [.15625, .2], atol=1.e-9)

    def test_rejects_clipped_and_implausibly_sized_targets(self):
        clipped = np.full_like(self.rgb, 255)
        clipped[:, :16, 8:24] = 0
        detection = self.camera.detect(clipped, 1., np.eye(3), 0.)
        self.assertTrue(detection.touches_border)
        self.assertIsNone(detection.offset_xy)
        self.assertIsNone(self.camera.detect(self.rgb, .4, np.eye(3), 0.).offset_xy)

    def test_acquires_a_plausible_pad_when_a_darker_region_dominates(self):
        shadow = self.rgb.copy()
        shadow[:, :20, :31] = 0
        self.assertIsNone(self.camera.detect(shadow, 1., np.eye(3), 0.).offset_xy)
        tracker = RelativePadTracker(self.camera, 0., .02)
        state = np.zeros(13)
        state[2:4] = [1., 1.]
        detection, offset = tracker.update(shadow, state, np.eye(3))
        self.assertEqual(detection.area_pixels, 256)
        np.testing.assert_allclose(offset, [.2, -.15625], atol=1.e-9)

    def test_tracker_uses_velocity_and_expires_after_clipping(self):
        tracker = RelativePadTracker(self.camera, 0., .1, max_age=.2)
        state = np.zeros(13)
        state[2:4] = (1., 1.)
        state[7] = .3
        _, offset = tracker.update(self.rgb, state, np.eye(3))
        np.testing.assert_allclose(offset, [.2, -.15625], atol=1.e-9)
        state[:2] = (123., -72.)
        state[7] = .5
        blank = np.full_like(self.rgb, 255)
        detection, offset = tracker.update(blank, state, np.eye(3))
        self.assertIsNone(detection.offset_xy)
        np.testing.assert_allclose(offset, [.16, -.15625], atol=1.e-9)
        tracker.update(blank, state, np.eye(3))
        self.assertIsNone(tracker.update(blank, state, np.eye(3))[1])
        tracker.reset()
        self.assertIsNone(tracker.update(blank, state, np.eye(3))[1])


if __name__ == "__main__":
    unittest.main()
