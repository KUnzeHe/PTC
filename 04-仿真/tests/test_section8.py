"""Minimal regression tests for the Section 8 criterion."""

import sys
import unittest
from pathlib import Path

import numpy as np


SIMULATION_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SIMULATION_DIR))

import ptc_sim as sim  # noqa: E402


class Section8Tests(unittest.TestCase):
    def test_log_average_identity(self):
        v = np.array([0.6, 0.3])
        w = np.array([0.4, 0.5])
        expected = np.mean(np.log(v / w))
        self.assertAlmostEqual(sim.gamma_N(v, w), expected, places=14)

    def test_gamma_sign_and_zero_mode_decay(self):
        num_steps = 30
        v = np.full(num_steps, 0.7)
        w = np.ones(num_steps)
        result = sim.analyze_section8_zero_mode(v, w)

        self.assertLess(result["gamma_N"], 0.0)
        self.assertLess(abs(result["zero_eigenvalue"]), 1e-12)
        self.assertLess(result["recurrence_error"], 1e-12)
        self.assertLess(result["b_weight"], 1e-20)
        self.assertAlmostEqual(result["fit_slope"], result["gamma_N"], places=10)
        self.assertAlmostEqual(
            result["xi_fit"], result["xi_from_gamma"], places=9
        )

    def test_swapping_couplings_reverses_gamma_and_localization(self):
        num_steps = 30
        v = np.full(num_steps, 0.7)
        w = np.ones(num_steps)
        left = sim.analyze_section8_zero_mode(v, w)
        right = sim.analyze_section8_zero_mode(w, v)

        self.assertAlmostEqual(right["gamma_N"], -left["gamma_N"], places=14)
        self.assertLess(left["fit_slope"], 0.0)
        self.assertGreater(right["fit_slope"], 0.0)


if __name__ == "__main__":
    unittest.main()
