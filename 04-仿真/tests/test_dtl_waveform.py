"""Regression tests for finite-edge DTL waveform surrogates."""

import sys
import unittest
from pathlib import Path

import numpy as np


SIMULATION_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SIMULATION_DIR))

import ptc_sim as sim  # noqa: E402


class DtlWaveformTests(unittest.TestCase):
    def test_zero_rise_preserves_exact_layers_and_propagation(self):
        n_layers = np.array([12.0, 14.0, 9.0])
        tau_layers = np.array([3.0e-9, 4.0e-9, 2.5e-9])
        sampled = sim.sample_raised_cosine_waveform(
            n_layers, tau_layers, rise_time=0.0
        )
        np.testing.assert_array_equal(sampled["n_segments"], n_layers)
        np.testing.assert_array_equal(sampled["dt_segments"], tau_layers)

        k = 2.1
        states = sim.propagate_sampled_waveform(
            k, sampled["n_segments"], sampled["dt_segments"]
        )
        expected = sim.multi_layer(
            1.0,
            sim.ETA_0 / n_layers[0],
            list(zip(n_layers, tau_layers)),
            k,
        )
        np.testing.assert_allclose(states[-1], expected, atol=1e-14)

    def test_constant_index_is_unchanged_by_nominal_ramps(self):
        n_layers = np.full(5, 13.0)
        tau_layers = np.full(5, 4.0e-9)
        sampled = sim.sample_raised_cosine_waveform(
            n_layers, tau_layers, rise_time=0.5e-9
        )
        np.testing.assert_allclose(sampled["n_segments"], 13.0)
        self.assertAlmostEqual(
            np.sum(sampled["dt_segments"]), np.sum(tau_layers), places=20
        )

    def test_uniform_loss_has_expected_amplitude_scaling(self):
        n_segments = np.array([12.0, 13.0, 14.0])
        dt_segments = np.array([1.0, 1.0, 1.0])
        reference_period = 1.0
        loss = 0.2
        lossless = sim.propagate_sampled_waveform(
            0.5, n_segments, dt_segments
        )
        lossy = sim.propagate_sampled_waveform(
            0.5,
            n_segments,
            dt_segments,
            amplitude_loss_per_period=loss,
            reference_period=reference_period,
        )
        np.testing.assert_allclose(
            lossy[-1], lossless[-1] * np.exp(-3.0 * loss), atol=1e-14
        )

    def test_phase_compensation_restores_layer_optical_time(self):
        n_layers = np.array([9.0, 13.0, 17.0, 13.0])
        t_bar = 0.3e-9
        rise_time = 0.25e-9
        compensated = sim.phase_compensated_durations(
            n_layers, t_bar, rise_time
        )
        sampled = sim.sample_raised_cosine_waveform(
            n_layers,
            compensated,
            rise_time,
            samples_per_shortest_layer=60,
            samples_per_rise=40,
        )
        boundaries = sampled["nominal_boundaries"]
        optical_times = []
        for start, stop in zip(boundaries[:-1], boundaries[1:]):
            mask = (
                (sampled["time_midpoints"] >= start)
                & (sampled["time_midpoints"] < stop)
            )
            optical_times.append(
                np.sum(
                    sampled["dt_segments"][mask]
                    / sampled["n_segments"][mask]
                )
            )
        np.testing.assert_allclose(optical_times, t_bar, rtol=2e-3)

    def test_compact_sampler_matches_dense_ramp_propagation(self):
        n_layers = np.array([9.0, 13.0, 17.0, 13.0])
        t_bar = 0.3e-9
        rise_time = 0.25e-9
        durations = sim.phase_compensated_durations(
            n_layers, t_bar, rise_time
        )
        dense = sim.sample_raised_cosine_waveform(
            n_layers,
            durations,
            rise_time,
            samples_per_shortest_layer=100,
            samples_per_rise=80,
        )
        compact = sim.sample_compact_raised_cosine_waveform(
            n_layers, durations, rise_time, samples_per_rise=80
        )
        self.assertAlmostEqual(
            dense["time_edges"][-1], compact["time_edges"][-1], places=19
        )
        k = np.pi / (2.0 * sim.C_0 * t_bar)
        dense_final = sim.propagate_sampled_waveform(
            k, dense["n_segments"], dense["dt_segments"]
        )[-1]
        compact_final = sim.propagate_sampled_waveform(
            k, compact["n_segments"], compact["dt_segments"]
        )[-1]
        np.testing.assert_allclose(compact_final, dense_final, rtol=3e-5)

    def test_causal_readout_rule_is_explicit(self):
        metrics = {
            "peak_offset_periods": 3.0,
            "interface_energy_fraction": 0.2,
            "left_amplitude_slope_per_period": 0.04,
            "right_amplitude_slope_per_period": -0.03,
        }
        self.assertTrue(sim.causal_readout_pass(metrics))
        metrics["right_amplitude_slope_per_period"] = 0.01
        self.assertFalse(sim.causal_readout_pass(metrics))

    def test_gaussian_skew_coherence_limits(self):
        harmonics = np.array([1.0, 3.0, 5.0])
        np.testing.assert_allclose(
            sim.gaussian_node_coherence(130e6, 0.0, harmonics), 1.0
        )
        coherence = sim.gaussian_node_coherence(130e6, 0.2e-9, harmonics)
        self.assertTrue(np.all(np.diff(coherence) < 0.0))
        self.assertTrue(np.all((coherence > 0.0) & (coherence < 1.0)))


if __name__ == "__main__":
    unittest.main()
