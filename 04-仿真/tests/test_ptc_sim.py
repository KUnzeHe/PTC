"""Regression tests for the unified public simulation API."""

import sys
import unittest
from pathlib import Path

import numpy as np


SIMULATION_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SIMULATION_DIR))

import ptc_sim as sim  # noqa: E402


class PublicApiTests(unittest.TestCase):
    def test_clean_ssh_labels(self):
        v_topological, w_topological = sim.ssh_couplings(4.0, 2.0)
        _, _, winding_topological = sim.winding_number(
            v_topological, w_topological
        )
        v_trivial, w_trivial = sim.ssh_couplings(2.0, 4.0)
        _, _, winding_trivial = sim.winding_number(v_trivial, w_trivial)
        self.assertAlmostEqual(winding_topological, 1.0, places=12)
        self.assertAlmostEqual(winding_trivial, 0.0, places=12)

    def test_disorder_is_reproducible_and_chiral(self):
        arguments = {
            "num_cells": 8,
            "random_seed": 20260807,
            "n_1_0": 2.0,
            "n_2_0": 2.1,
            "disorder_fraction": 0.18,
            "t_bar": 1e-15,
        }
        first = sim.generate_disordered_layers(**arguments)
        second = sim.generate_disordered_layers(**arguments)
        for first_array, second_array in zip(first, second):
            np.testing.assert_array_equal(first_array, second_array)

        mapping = sim.build_generalized_problem(first[0], first[1])
        results = sim.solve_and_check_mapping(mapping)
        self.assertLess(results["metrics"]["chiral_error"], 1e-13)
        self.assertLess(results["metrics"]["eigenvalue_error"], 1e-12)
        self.assertLess(
            results["metrics"]["field_reconstruction_error"], 1e-11
        )

    def test_each_task_writes_to_its_own_result_directory(self):
        expected_directories = {
            "theory_validation": "01-理论推导与数值验证/结果",
            "uniform_disorder": "02-实际数值仿真/01-均匀随机相变/结果",
            "disordered_spectrum": "02-实际数值仿真/02-无序能谱与态/结果",
            "dtl": "02-实际数值仿真/03-DTL实验仿真/结果",
        }
        for group, relative_directory in expected_directories.items():
            with self.subTest(group=group):
                self.assertEqual(
                    sim.result_path(group, "example.npz").parent,
                    sim.SIMULATION_DIR / relative_directory,
                )

    def test_unknown_result_group_is_rejected(self):
        with self.assertRaises(ValueError):
            sim.result_path("unknown", "example.npz")


if __name__ == "__main__":
    unittest.main()
