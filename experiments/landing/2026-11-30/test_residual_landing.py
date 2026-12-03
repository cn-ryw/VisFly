import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from contact_landing import PAD_HEIGHT
from paper_landing import STEPS
from residual_landing import BrakingActor, BrakingBatch, reference_fraction
from train_residual import Samples, load_journal, store_block
from visual_servo import landing_action


class BrakingTests(unittest.TestCase):
    def test_soft_descent_only_changes_the_near_ground_approach(self):
        rotation = np.eye(3)
        offset = np.zeros(2)
        velocity = np.array([0., 0., -.5])
        for altitude, target, speed in ((.9, offset, velocity), (.2, None, velocity),
                                        (PAD_HEIGHT + .1, offset, np.zeros(3))):
            np.testing.assert_array_equal(
                landing_action(altitude, speed, rotation, target),
                landing_action(altitude, speed, rotation, target, descent_scale=.5),
            )
        original = landing_action(.20, velocity, rotation, offset)
        softened = landing_action(.20, velocity, rotation, offset, descent_scale=.5)
        self.assertGreater(softened[0], original[0])
        np.testing.assert_array_equal(softened[1:], original[1:])

    def test_residual_keeps_roll_pitch_and_yaw_and_clips_thrust_delta(self):
        features = np.zeros((3, 16), dtype=np.float32)
        controls = np.array([[.05, .2, -.2, .3], [.01, .4, .1, -.1], [-.01, -.32, .33, 0.]], dtype=np.float32)
        batch = BrakingBatch(features, controls, np.array([.02, .03, 0.], dtype=np.float32), np.repeat(np.eye(3)[None], 3, axis=0))
        commands = batch.apply(np.array([-2., 3., .9], dtype=np.float32))
        np.testing.assert_array_equal(commands[:, 1:], controls[:, 1:])
        np.testing.assert_allclose(commands[:, 0] - controls[:, 0], [0., .03, 0.])
        np.testing.assert_array_equal(batch.controls, controls)

    def test_reference_increases_braking_for_a_faster_approach(self):
        features = np.zeros((2, 16), dtype=np.float32)
        features[:, 0] = .20
        features[:, 1] = 1.
        features[:, 7] = [-.2, -.45]
        rotations = np.repeat(np.eye(3)[None], 2, axis=0)
        fractions = reference_fraction(features, rotations)
        self.assertGreater(fractions[1], fractions[0])
        self.assertTrue(((0 <= fractions) & (fractions <= 1)).all())

    def test_resume_restores_committed_labels_and_rejects_bad_fingerprints(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            journal = output / "journal"
            journal.mkdir()
            actor = BrakingActor()
            optimizer = torch.optim.Adam(actor.parameters(), lr=.001)
            store_block(journal, 0, actor, optimizer,
                        {"block": 0, "training_seed": 0, "policy_interactions": 0, "optimizer_updates": 0})
            samples = Samples(10)
            examples = np.ones((2, 16), np.float32)
            labels = np.array([.1, .9], np.float32)
            samples.extend(examples, labels)
            store_block(journal, 1, actor, optimizer, {
                "block": 1, "training_seed": 0, "policy_interactions": 2 * STEPS, "optimizer_updates": 64,
                "labeled_active_steps": 2,
            }, samples)
            (journal / ".0002-uncommitted").mkdir()
            identity = {"training_seed": 0, "agents": 2, "pilot": False}
            replay = Samples(10)
            self.assertEqual(len(load_journal(output, journal, identity, replay)), 2)
            np.testing.assert_array_equal(replay.features[:replay.size], examples)
            np.testing.assert_array_equal(replay.labels[:replay.size], labels)
            (journal / "0001" / "labels.npz").write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "labels fingerprint"):
                load_journal(output, journal, identity, Samples(10))


if __name__ == "__main__":
    unittest.main()
