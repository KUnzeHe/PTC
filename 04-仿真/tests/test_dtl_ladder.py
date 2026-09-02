"""Regression tests for the effective 64-cell DTL ladder model."""

import sys
import unittest
from pathlib import Path

import numpy as np


SIMULATION_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SIMULATION_DIR))

import ptc_sim as sim  # noqa: E402


class DtlLadderTests(unittest.TestCase):
    def setUp(self):
        self.geometry = sim.infer_effective_cell_geometry(
            distributed_inductance=227.84e-9,
            loaded_inductance=30e-9,
            epsilon_eff_reference=168.783755,
            bloch_impedance=28.33,
        )

    def test_reported_impedance_reconstructs_consistent_cell_scale(self):
        self.assertAlmostEqual(
            self.geometry["reconstructed_impedance"], 28.33, places=11
        )
        self.assertAlmostEqual(
            1e3 * self.geometry["cell_length"], 30.877431, places=6
        )
        wavelength_count = sim.guided_wavelength_count(
            num_cells=64,
            cell_length=self.geometry["cell_length"],
            phase_index=self.geometry["phase_index_reference"],
            frequency=65e6,
        )
        self.assertAlmostEqual(wavelength_count, 5.438266, places=6)

    def test_mode_11_matches_target_and_static_matrix_dispersion(self):
        nearest = sim.nearest_open_ladder_mode(
            num_cells=64,
            cell_inductance=self.geometry["cell_inductance"],
            cell_capacitance=self.geometry["cell_capacitance_reference"],
            target_frequency=65e6,
        )
        self.assertEqual(nearest["mode_number"], 11)
        self.assertAlmostEqual(nearest["frequency"] / 1e6, 64.942172, places=5)

        matrix = sim.ladder_state_matrix(
            num_cells=64,
            cell_inductance=self.geometry["cell_inductance"],
            cell_capacitance=self.geometry["cell_capacitance_reference"],
        )
        poles = np.linalg.eigvals(matrix)
        positive_frequencies = np.sort(
            np.imag(poles[np.imag(poles) > 1.0]) / (2.0 * np.pi)
        )
        analytic = sim.open_ladder_mode_frequencies(
            64,
            self.geometry["cell_inductance"],
            self.geometry["cell_capacitance_reference"],
        )[1:]
        np.testing.assert_allclose(positive_frequencies, analytic, rtol=2e-13)

    def test_charge_state_keeps_temporal_jump_continuity(self):
        num_cells = 4
        capacitance = self.geometry["cell_capacitance_reference"]
        initial = np.concatenate(
            (np.full(num_cells, capacitance), np.zeros(num_cells - 1))
        )
        simulation = sim.simulate_piecewise_uniform_ladder(
            time_edges=np.array([0.0, 0.2e-9, 0.4e-9]),
            capacitance_segments=np.array([capacitance, 2.0 * capacitance]),
            initial_state=initial,
            num_cells=num_cells,
            cell_inductance=self.geometry["cell_inductance"],
            maximum_step=5e-12,
        )
        np.testing.assert_allclose(
            simulation["state"],
            np.repeat(initial[np.newaxis, :], 3, axis=0),
        )
        self.assertAlmostEqual(
            simulation["energy"][1] / simulation["energy"][0],
            0.5,
            places=12,
        )

    def test_lossless_open_mode_conserves_energy(self):
        capacitance = self.geometry["cell_capacitance_reference"]
        initial = sim.open_ladder_mode_state(16, 3, capacitance)
        time_edges = np.linspace(0.0, 40e-9, 161)
        simulation = sim.simulate_piecewise_uniform_ladder(
            time_edges=time_edges,
            capacitance_segments=np.full(time_edges.size - 1, capacitance),
            initial_state=initial,
            num_cells=16,
            cell_inductance=self.geometry["cell_inductance"],
            maximum_step=10e-12,
        )
        normalized = simulation["energy"] / simulation["energy"][0]
        self.assertLess(float(np.max(np.abs(normalized - 1.0))), 2e-9)

    def test_analytic_mode_state_is_a_positive_frequency_eigenstate(self):
        capacitance = self.geometry["cell_capacitance_reference"]
        mode = sim.open_ladder_traveling_state(
            num_cells=64,
            mode_number=11,
            cell_inductance=self.geometry["cell_inductance"],
            cell_capacitance=capacitance,
        )
        matrix = sim.ladder_state_matrix(
            num_cells=64,
            cell_inductance=self.geometry["cell_inductance"],
            cell_capacitance=capacitance,
        )
        residual = np.linalg.norm(
            matrix @ mode["state"] - mode["pole"] * mode["state"]
        ) / np.linalg.norm(mode["pole"] * mode["state"])
        self.assertLess(residual, 1e-12)
        self.assertAlmostEqual(mode["frequency"] / 1e6, 64.942172, places=5)

    def test_fifty_ohm_terminal_exposes_short_residence_time(self):
        pole = sim.ladder_modal_pole(
            num_cells=64,
            cell_inductance=self.geometry["cell_inductance"],
            cell_capacitance=self.geometry["cell_capacitance_reference"],
            target_frequency=65e6,
            left_termination=50.0,
            right_termination=50.0,
        )
        self.assertAlmostEqual(pole["frequency"] / 1e6, 64.5481, places=3)
        self.assertAlmostEqual(
            pole["amplitude_time_constant"] * 1e9, 73.9534, places=2
        )
        self.assertLess(pole["quality_factor"], 16.0)

    def test_mode_aligned_temporal_sequence_matches_continuum_final_state_proxy(self):
        mode_frequency = sim.open_ladder_mode_frequencies(
            64,
            self.geometry["cell_inductance"],
            self.geometry["cell_capacitance_reference"],
        )[11]
        reference_index = np.sqrt(168.783755)
        t_bar = 1.0 / (4.0 * mode_frequency * reference_index)
        n_segments = np.array(
            [1.20 * reference_index, reference_index, 8.923, reference_index, 17.321]
        )
        durations = t_bar * n_segments
        time_edges = np.concatenate(([0.0], np.cumsum(durations)))
        capacitance = sim.effective_cell_capacitance(
            n_segments**2, self.geometry["cell_length"]
        )
        initial = sim.open_ladder_traveling_state(
            64,
            11,
            self.geometry["cell_inductance"],
            capacitance[0],
        )["state"]
        ladder = sim.simulate_piecewise_uniform_ladder(
            time_edges=time_edges,
            capacitance_segments=capacitance,
            initial_state=initial,
            num_cells=64,
            cell_inductance=self.geometry["cell_inductance"],
            maximum_step=10e-12,
        )
        ladder_proxy = (
            ladder["energy"][-1]
            * capacitance[-1]
            / capacitance[0]
            / ladder["energy"][0]
        )

        continuum = sim.propagate_sampled_waveform(
            np.pi / (2.0 * sim.C_0 * t_bar),
            n_segments,
            durations,
        )
        continuum_proxy = sim.normalized_waveform_energy(
            continuum, n_segments
        )
        continuum_proxy = continuum_proxy[-1] / continuum_proxy[0]
        self.assertAlmostEqual(ladder_proxy, continuum_proxy, places=6)


if __name__ == "__main__":
    unittest.main()
