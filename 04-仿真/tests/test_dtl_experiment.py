"""Regression tests for the DTL binary-interface feasibility helpers."""

import sys
import unittest
from pathlib import Path

import numpy as np


SIMULATION_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SIMULATION_DIR))

import ptc_sim as sim  # noqa: E402


class DtlExperimentTests(unittest.TestCase):
    def test_binary_transition_and_balanced_design_are_analytic(self):
        ratio = 1.05
        critical = sim.binary_critical_disorder(ratio)
        self.assertAlmostEqual(
            sim.binary_gamma_infinite(ratio, critical), 0.0, places=14
        )

        design = sim.same_parent_balanced_design(0.35)
        self.assertAlmostEqual(
            design["gamma_left"], -design["gamma_right"], places=14
        )
        self.assertAlmostEqual(
            design["localization_length"],
            1.0 / design["gamma_left"],
            places=14,
        )

    def test_binary_interface_is_reproducible_and_keeps_optical_time(self):
        arguments = {
            "left_cells": 12,
            "right_cells": 20,
            "n_1": 13.0,
            "n_2_left": 14.04,
            "n_2_right_mean": 13.13,
            "disorder_strength": 0.30,
            "t_bar": 0.3e-9,
            "random_seed": 17,
        }
        first = sim.build_binary_interface_layers(**arguments)
        second = sim.build_binary_interface_layers(**arguments)
        np.testing.assert_array_equal(first["n_layers"], second["n_layers"])
        np.testing.assert_allclose(
            first["tau_layers"] / first["n_layers"], arguments["t_bar"]
        )
        self.assertEqual(
            set(np.unique(first["binary_signs"])), {-1.0, 1.0}
        )
        self.assertFalse(first["balanced_pattern"])
        balanced = sim.build_binary_interface_layers(
            **arguments, balanced_pattern=True
        )
        self.assertTrue(balanced["balanced_pattern"])
        self.assertLessEqual(abs(np.sum(balanced["binary_signs"])), 1.0)

    def test_general_recurrence_matches_exact_mapping_at_chiral_point(self):
        design = sim.build_binary_interface_layers(
            left_cells=8,
            right_cells=12,
            n_1=13.0,
            n_2_left=14.04,
            n_2_right_mean=13.13,
            disorder_strength=0.30,
            t_bar=0.3e-9,
            random_seed=5,
        )
        k_0 = np.pi / (2.0 * sim.C_0 * 0.3e-9)
        recurrence = sim.general_recurrence_operator(
            design["n_layers"], design["tau_layers"], k_0
        )
        mapping = sim.build_generalized_problem(design["n_1"], design["n_2"])
        np.testing.assert_allclose(
            recurrence["operator"], mapping["H_eff"], atol=1e-14
        )
        self.assertLess(recurrence["chiral_error_relative"], 1e-14)

    def test_duration_errors_break_chiral_symmetry(self):
        design = sim.build_binary_interface_layers(
            left_cells=8,
            right_cells=12,
            n_1=13.0,
            n_2_left=14.04,
            n_2_right_mean=13.13,
            disorder_strength=0.30,
            t_bar=0.3e-9,
            random_seed=5,
        )
        rng = np.random.default_rng(23)
        erroneous_tau = design["tau_layers"] * (
            1.0 + 0.02 * rng.normal(size=design["tau_layers"].size)
        )
        k_0 = np.pi / (2.0 * sim.C_0 * 0.3e-9)
        recurrence = sim.general_recurrence_operator(
            design["n_layers"], erroneous_tau, k_0
        )
        self.assertGreater(recurrence["chiral_error_relative"], 1e-3)
        self.assertGreater(recurrence["max_diagonal"], 1e-3)


if __name__ == "__main__":
    unittest.main()
