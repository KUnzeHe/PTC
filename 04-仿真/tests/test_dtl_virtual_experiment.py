"""Lightweight checks for the joint DTL virtual experiment."""

import importlib.util
import sys
import unittest
from pathlib import Path


SIMULATION_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SIMULATION_DIR))
SCRIPT = (
    SIMULATION_DIR
    / "02-实际数值仿真"
    / "03-DTL实验仿真"
    / "dtl_virtual_experiment_gate.py"
)
SPEC = importlib.util.spec_from_file_location("dtl_virtual_gate", SCRIPT)
virtual = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(virtual)


class DtlVirtualExperimentTests(unittest.TestCase):
    def test_virtual_case_is_reproducible(self):
        arguments = {
            "modulation_frequency": 130e6,
            "disorder_strength": 0.32,
            "disorder_seed": 3,
            "realization_seed": 99,
            "rise_time": 0.25e-9,
            "index_error_sigma": 0.0002,
            "optical_time_error_sigma": 0.0002,
            "amplitude_loss_per_period": 0.02,
            "left_cells": 12,
            "right_cells": 20,
        }
        first = virtual.simulate_virtual_case(**arguments)
        second = virtual.simulate_virtual_case(**arguments)
        self.assertEqual(first["sample_log_ratio"], second["sample_log_ratio"])
        self.assertEqual(
            first["early"]["peak_offset_periods"],
            second["early"]["peak_offset_periods"],
        )

    def test_strict_rule_requires_negative_sample_log_ratio(self):
        run = {
            "sample_log_ratio": 0.01,
            "early": {
                "peak_offset_periods": 2.0,
                "interface_energy_fraction": 0.2,
                "left_amplitude_slope_per_period": 0.05,
                "right_amplitude_slope_per_period": -0.2,
            },
        }
        self.assertFalse(virtual.strict_discrimination_pass(run))


if __name__ == "__main__":
    unittest.main()
