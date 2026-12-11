"""Smoke tests. Run: python3 -m unittest discover -s tests -v"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bayesian_hydrogen.data import TRUE_BETA, design_from_frame, generate_synthetic
from bayesian_hydrogen.diagnostics import effective_sample_size, r_hat
from bayesian_hydrogen.model import log_posterior, run_chain, run_chains
from main import posterior_predictive


class TestModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = generate_synthetic(42)
        cls.X = design_from_frame(cls.df)
        cls.y = cls.df["refuelling_events"].to_numpy(dtype=float)

    def test_synthetic_data_shape_and_label(self):
        self.assertEqual(len(self.df), 6 * 180)
        self.assertTrue((self.df["data_type"] == "synthetic").all())
        self.assertTrue((self.df["refuelling_events"] >= 0).all())

    def test_log_posterior_finite_and_better_at_truth_than_far_away(self):
        at_truth = log_posterior(TRUE_BETA, self.X, self.y)
        far = log_posterior(np.array([0.0, 0.0, 0.0, 0.0]), self.X, self.y)
        self.assertTrue(np.isfinite(at_truth))
        self.assertGreater(at_truth, far)

    def test_mcmc_recovers_known_parameters(self):
        draws, rate = run_chain(self.X, self.y, n_iter=6000, burn_in=1500, seed=1)
        means = draws.mean(axis=0)
        for estimate, truth in zip(means, TRUE_BETA):
            self.assertAlmostEqual(estimate, truth, delta=0.20)
        self.assertGreater(rate, 0.05)
        self.assertLess(rate, 0.90)

    def test_diagnostics_on_well_mixed_chains(self):
        chains, _ = run_chains(self.X, self.y, n_chains=4, n_iter=4000, burn_in=1000, seed=3)
        self.assertTrue(np.all(r_hat(chains) < 1.05))
        self.assertTrue(np.all(effective_sample_size(chains) > 200))

    def test_scenarios_ordered_low_central_high(self):
        rng = np.random.default_rng(0)
        flat = TRUE_BETA + rng.normal(0, 0.03, size=(2000, 4))
        scen = posterior_predictive(flat)
        means = scen.groupby("scenario")["mean_kg_per_day"].mean()
        self.assertLess(means["Low adoption"], means["Central adoption"])
        self.assertLess(means["Central adoption"], means["High adoption"])
        self.assertTrue(scen["prob_exceeds_capacity"].between(0, 1).all())


if __name__ == "__main__":
    unittest.main()
