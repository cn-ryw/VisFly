import unittest

import numpy as np
import torch

from relative_policy import LandingActor


class AbsoluteCoordinateAblationTests(unittest.TestCase):
    def test_raw_policy_masks_only_absolute_xy_for_fit_and_predict(self):
        torch.manual_seed(7)
        raw = LandingActor("raw")
        masked = LandingActor("raw", mask_absolute_xy=True)
        masked.load_state_dict(raw.state_dict())
        features = torch.randn(2, 15)
        original = features.clone()
        changed_xy = features.clone()
        changed_xy[:, :2] += 30.
        zeroed_xy = features.clone()
        zeroed_xy[:, :2] = 0.
        color = torch.zeros((2, 3, 64, 64), dtype=torch.uint8)

        self.assertFalse(torch.equal(raw(features, color), raw(changed_xy, color)))
        torch.testing.assert_close(masked(changed_xy, color), raw(zeroed_xy, color), rtol=0., atol=0.)
        np.testing.assert_array_equal(
            masked.predict({"features": features, "color": color}),
            masked.predict({"features": changed_xy, "color": color}),
        )
        torch.testing.assert_close(features, original, rtol=0., atol=0.)


if __name__ == "__main__":
    unittest.main()
