import os
from pathlib import Path
from types import SimpleNamespace
import unittest

from run_training import configure_seed
from verify_training import weights


class TrainingSeed(unittest.TestCase):
    def test_constructor_and_model(self):
        for seed in (42, 43):
            rl = SimpleNamespace(training_params={'seed': 42}, MultiNavigationEnv=lambda **kwargs: kwargs)
            configure_seed(rl, seed)
            self.assertEqual(rl.training_params['seed'], seed)
            self.assertEqual(rl.MultiNavigationEnv(num_scene=24), dict(num_scene=24, seed=seed))

    @unittest.skipUnless(os.getenv("CROSSING_PREVIOUS"), "requires previous seed 42 archive")
    def test_wrong_seed_rejected(self):
        path = Path(os.environ["CROSSING_PREVIOUS"]).parent / 'paper-crossing-20261123'
        weights(path, 0)
        with self.assertRaises(AssertionError):
            weights(path, 0, expected_seed=43)
