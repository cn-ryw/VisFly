import unittest

from training_success import rolling_success


class TrainingSuccessTest(unittest.TestCase):
    def test_window_uses_finished_episodes_instead_of_elapsed_steps(self):
        demo = [{"agent_steps": n, "round": 0, "teacher_share": 1, "outcome": "settled"}
                for n in range(1, 101)]
        failures = [{"training_collection_steps": 500, "round": 1, "teacher_share": .65, "outcome": "timeout"}] * 2
        timeline = list(rolling_success(demo + failures))
        self.assertEqual(timeline[98]["training_success_rate_last_100"], "")
        self.assertEqual(timeline[99]["training_success_rate_last_100"], 1.)
        self.assertEqual(timeline[-1]["window_count"], 100)
        self.assertEqual(timeline[-1]["training_success_rate_last_100"], .98)

    def test_rejects_out_of_order_events(self):
        events = [{"agent_steps": n, "round": 0, "teacher_share": 1, "outcome": "settled"} for n in (3, 2)]
        with self.assertRaisesRegex(ValueError, "out of interaction order"):
            list(rolling_success(events))
