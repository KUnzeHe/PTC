"""Tests for the measured-DTL data contract and gate."""

import json
import sys
import tempfile
import unittest
from pathlib import Path


SIMULATION_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SIMULATION_DIR))

import ptc_sim as sim  # noqa: E402


class DtlMeasurementTests(unittest.TestCase):
    def template_bundle(self):
        path = (
            SIMULATION_DIR
            / "02-实际数值仿真"
            / "03-DTL实验仿真"
            / "配置"
            / "dtl_measurement_bundle_template.json"
        )
        return json.loads(path.read_text(encoding="utf-8"))

    def populated_bundle(self):
        bundle = self.template_bundle()
        bundle["metadata"]["data_status"] = "measured"
        bundle["operating_point"].update(
            {
                "sequence_profile": "compact_pilot_12_32",
                "modulation_frequency_Hz": 130e6,
                "probe_frequency_Hz": 65e6,
                "rise_time_s": 0.24e-9,
                "rms_residual_optical_time_fraction": 0.00015,
                "usable_harmonic": 5,
            }
        )
        for state in bundle["state_calibration"]:
            state["bias_V"] = -2.0
            state["measured_n_eff"] = state["target_n_eff"]
            state["z_eff_ohm"] = 50.0
            state["attenuation_np_per_m"] = 0.1
        bundle["node_waveforms"].update(
            {
                "waveform_file": "measured_node_waveforms.npz",
                "rms_timing_skew_s": 50e-12,
            }
        )
        bundle["s_parameters"]["data_file"] = "measured_sparameters.s2p"
        bundle["linear_window"]["duration_s"] = 1.3e-6
        return bundle

    def test_empty_template_is_blocked_as_incomplete(self):
        result = sim.validate_dtl_measurement_bundle(self.template_bundle())
        self.assertEqual(result["status"], "blocked-incomplete-data")

    def test_populated_bundle_passes_early_gate(self):
        result = sim.validate_dtl_measurement_bundle(self.populated_bundle())
        self.assertEqual(result["status"], "pass")

    def test_sustained_gate_uses_tighter_optical_time_limit(self):
        result = sim.validate_dtl_measurement_bundle(
            self.populated_bundle(), readout_window="sustained"
        )
        self.assertEqual(result["status"], "pass")
        bundle = self.populated_bundle()
        bundle["operating_point"][
            "rms_residual_optical_time_fraction"
        ] = 0.0003
        result = sim.validate_dtl_measurement_bundle(
            bundle, readout_window="sustained"
        )
        self.assertEqual(result["status"], "fail")

    def test_sequence_profile_selects_compact_or_long_window(self):
        compact = self.populated_bundle()
        compact["linear_window"]["duration_s"] = 0.40e-6
        result = sim.validate_dtl_measurement_bundle(compact)
        self.assertEqual(result["status"], "pass")

        long_storage = self.populated_bundle()
        long_storage["operating_point"][
            "sequence_profile"
        ] = "long_storage_48_96"
        long_storage["linear_window"]["duration_s"] = 0.40e-6
        result = sim.validate_dtl_measurement_bundle(long_storage)
        self.assertEqual(result["status"], "fail")

    def test_command_mode_requires_declared_raw_files_to_exist(self):
        bundle = self.populated_bundle()
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            (directory / "measured_node_waveforms.npz").write_bytes(b"test")
            (directory / "measured_sparameters.s2p").write_text(
                "! test\n", encoding="utf-8"
            )
            result = sim.validate_dtl_measurement_bundle(
                bundle,
                base_directory=directory,
                require_files=True,
            )
            self.assertEqual(result["status"], "pass")
            (directory / "measured_sparameters.s2p").unlink()
            result = sim.validate_dtl_measurement_bundle(
                bundle,
                base_directory=directory,
                require_files=True,
            )
            self.assertEqual(result["status"], "fail")


if __name__ == "__main__":
    unittest.main()
