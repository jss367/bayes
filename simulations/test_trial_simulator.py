import unittest
from unittest.mock import patch

from trial_simulator import TrialParams, TrialSimulator


class FixedSampleTest(unittest.TestCase):
    def test_interim_significance_disappears_before_final_analysis(self):
        simulator = TrialSimulator(TrialParams(p_treatment=0.5, p_control=0.5, max_n_per_arm=8, seed=42))
        # Treatment wins the first four pairs and control wins the last four.
        draws = [0.1, 0.9] * 4 + [0.9, 0.1] * 4
        with patch.object(simulator, "rng", wraps=simulator.rng) as rng:
            rng.random.side_effect = draws
            result = simulator.run_trial()

        self.assertLess(result.steps[3].p_value, simulator.params.frequentist_alpha)
        self.assertEqual(result.steps[-1].p_value, 1.0)
        self.assertEqual(result.frequentist_stopped_at, 8)
        self.assertEqual(result.frequentist_conclusion, "not_significant")
