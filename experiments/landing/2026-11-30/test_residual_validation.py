import unittest

from residual_study_report import paired_difference
from residual_validation import summarize


class ResidualValidationTests(unittest.TestCase):
    def test_original_scene_requires_488_of_500_for_a_96_percent_lower_bound(self):
        settings = {"seeds": [57000, 57499], "min_lower_bound": .96}
        for successes, accepted in ((487, False), (488, True)):
            rows = [{
                "native_success": index < successes, "native_outcome": "success" if index < successes else "timeout",
                "steps": 100, "start_outside": True, "correction_steps": 20, "target_available_on_first_step": True,
            } for index in range(500)]
            summary = summarize(rows, True, settings)
            self.assertEqual(summary["episodes"], 500)
            self.assertEqual(summary["successes"], successes)
            self.assertEqual(summary["passed"], accepted)
            self.assertEqual(summary["evaluation_interactions"], 50000)

    def test_paired_summary_uses_discordant_successes_and_checks_initial_observations(self):
        def rows(outcomes):
            return [{"seed": index, "initial_obs_sha256": {key: str(index) for key in ("state", "color", "target")},
                     "contact_success": ok} for index, ok in enumerate(outcomes)]

        residual = rows([True, True, False, True])
        control = rows([True, False, True, False])
        result = paired_difference(residual, control, False)
        self.assertEqual(result["new_only"], 2)
        self.assertEqual(result["control_only"], 1)
        self.assertEqual(result["success_rate_difference"], .25)
        lower, upper = paired_difference(rows([True] * 6), rows([False] * 6), False)[
            "paired_bonferroni_exact_95_percent_interval"
        ]
        self.assertLess(lower, 1.)
        self.assertEqual(upper, 1.)
        control[0]["initial_obs_sha256"]["color"] = "other"
        with self.assertRaisesRegex(ValueError, "fixed initial observations"):
            paired_difference(residual, control, False)


if __name__ == "__main__":
    unittest.main()
