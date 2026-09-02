"""Finite-size real-space winding checks for Section 9."""

import sys
import unittest
from pathlib import Path

import numpy as np


SIMULATION_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SIMULATION_DIR))

import ptc_sim as sim  # noqa: E402


class Section9Tests(unittest.TestCase):
    def test_clean_trivial_and_topological_limits(self):
        num_cells = 120
        trivial = sim.finite_winding_number(
            np.full(num_cells, 1.2), np.full(num_cells - 1, 0.8)
        )
        topological = sim.finite_winding_number(
            np.full(num_cells, 0.8), np.full(num_cells - 1, 1.2)
        )
        self.assertLess(abs(trivial), 1e-6)
        self.assertLess(abs(topological - 1.0), 1e-6)

    def test_bulk_window_converges_away_from_transition(self):
        num_cells = 120
        v = np.full(num_cells, 0.8)
        w = np.full(num_cells - 1, 1.2)
        estimates = [
            sim.finite_winding_number(v, w, bulk_fraction=fraction)
            for fraction in (0.4, 0.5, 0.6)
        ]
        self.assertLess(np.ptp(estimates), 1e-5)

    def test_open_chain_lengths_are_checked(self):
        with self.assertRaises(ValueError):
            sim.finite_winding_number(np.ones(8), np.ones(8))


if __name__ == "__main__":
    unittest.main()
