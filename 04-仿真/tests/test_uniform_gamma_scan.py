"""Checks for the Section 7--8 uniform-disorder scan building blocks."""

import sys
import unittest
from pathlib import Path

import numpy as np


SIMULATION_DIR = Path(__file__).resolve().parents[1]
UNIFORM_TASK_DIR = (
    SIMULATION_DIR / "02-实际数值仿真" / "01-均匀随机相变"
)
sys.path.insert(0, str(SIMULATION_DIR))
sys.path.insert(0, str(UNIFORM_TASK_DIR))

import ptc_sim as sim  # noqa: E402
import uniform_gamma_local_fine_scan as local_fine  # noqa: E402
import uniform_gamma_seed_convergence as convergence  # noqa: E402


class UniformGammaScanTests(unittest.TestCase):
    def test_external_disorder_keeps_internal_layers_fixed(self):
        delta = np.linspace(-1.0, 1.0, 7)
        n_1, n_2, tau_1, tau_2 = sim.uniform_external_layers(
            num_cells=6,
            n_1_0=2.0,
            n_2_0=2.1,
            W=0.4,
            delta=delta,
            t_bar=1e-15,
        )
        np.testing.assert_array_equal(n_1, np.full(6, 2.0))
        np.testing.assert_allclose(n_2, 2.1 * (1.0 + 0.4 * delta))
        np.testing.assert_allclose(tau_1 / n_1, 1e-15, rtol=0.0, atol=1e-30)
        np.testing.assert_allclose(tau_2 / n_2, 1e-15, rtol=0.0, atol=1e-30)

    def test_lightweight_couplings_match_full_mapping(self):
        delta = np.array([-0.7, 0.2, 0.8, -0.1, 0.4, -0.5, 0.1])
        n_1, n_2, _, _ = sim.uniform_external_layers(
            num_cells=6,
            n_1_0=2.0,
            n_2_0=2.1,
            W=0.35,
            delta=delta,
            t_bar=1e-15,
        )
        v, w = sim.effective_couplings(n_1, n_2)
        full = sim.build_generalized_problem(n_1, n_2)
        np.testing.assert_allclose(v, full["v"], atol=1e-14)
        np.testing.assert_allclose(w, full["w"], atol=1e-14)

    def test_common_index_scaling_does_not_change_effective_couplings(self):
        n_1 = np.array([2.0, 2.0, 2.0, 2.0])
        n_2 = np.array([2.1, 1.9, 2.2, 2.0, 2.15])
        v, w = sim.effective_couplings(n_1, n_2)
        scaled_v, scaled_w = sim.effective_couplings(3.7 * n_1, 3.7 * n_2)
        np.testing.assert_allclose(scaled_v, v, atol=1e-14)
        np.testing.assert_allclose(scaled_w, w, atol=1e-14)

    def test_nested_seed_sequences_use_identical_prefixes(self):
        seed = np.random.SeedSequence([20260814, 7])
        long_pattern = np.random.default_rng(seed).uniform(-1.0, 1.0, 802)
        seed = np.random.SeedSequence([20260814, 7])
        repeated_pattern = np.random.default_rng(seed).uniform(-1.0, 1.0, 102)
        np.testing.assert_array_equal(long_pattern[:102], repeated_pattern)

    def test_seed_crossing_solver_finds_a_bracketed_zero(self):
        crossing, residual, lower, upper = convergence.bounded_zero_crossing(
            lambda W: W - 0.375
        )
        self.assertLess(lower, 0.0)
        self.assertGreater(upper, 0.0)
        self.assertAlmostEqual(crossing, 0.375, places=10)
        self.assertLess(residual, 1e-12)

    def test_W_zero_is_independent_of_delta_and_clean_trivial(self):
        n_1_a, n_2_a, _, _ = sim.uniform_external_layers(
            6, 2.0, 2.1, 0.0, np.linspace(-1.0, 1.0, 7), 1e-15
        )
        n_1_b, n_2_b, _, _ = sim.uniform_external_layers(
            6, 2.0, 2.1, 0.0, np.linspace(1.0, -1.0, 7), 1e-15
        )
        v_a, w_a = sim.effective_couplings(n_1_a, n_2_a)
        v_b, w_b = sim.effective_couplings(n_1_b, n_2_b)
        gamma_a = sim.gamma_N(v_a[:-1], w_a)
        gamma_b = sim.gamma_N(v_b[:-1], w_b)
        self.assertAlmostEqual(gamma_a, gamma_b, places=14)
        self.assertGreater(gamma_a, 0.0)

    def test_local_fine_grid_is_uniform_and_covers_coarse_brackets(self):
        spacing = np.diff(local_fine.W_VALUES)
        np.testing.assert_allclose(spacing, local_fine.CONFIG["W_step"], atol=1e-14)
        self.assertLessEqual(local_fine.W_VALUES[0], 0.476190)
        self.assertGreaterEqual(local_fine.W_VALUES[-1], 0.571429)
        self.assertLess(local_fine.CONFIG["W_step"], 1.0 / 21.0)

    def test_local_crossing_estimate_uses_the_unique_sign_change(self):
        W_values = np.array([0.50, 0.51, 0.52, 0.53])
        values = np.array([0.03, 0.01, -0.01, -0.03])
        crossing, index = local_fine.zero_crossing_estimate(values, W_values)
        self.assertEqual(index, 1)
        self.assertAlmostEqual(crossing, 0.515, places=14)

    def test_local_scan_reuses_each_pattern_across_W(self):
        delta = local_fine.sample_delta(20, 3)
        first = local_fine.sample_curve(20, delta)
        second = local_fine.sample_curve(20, delta.copy())
        np.testing.assert_array_equal(first, second)

    def test_local_bootstrap_preserves_the_W_axis(self):
        rng = np.random.default_rng(5)
        samples = rng.normal(size=(local_fine.NUM_RATIOS_VALUES.size, local_fine.W_VALUES.size, local_fine.NUM_SAMPLES))
        trend = np.linspace(1.0, -1.0, local_fine.W_VALUES.size)
        samples = 0.01 * samples + trend[np.newaxis, :, np.newaxis]
        intervals, valid_counts = local_fine.bootstrap_crossing_intervals(samples)
        self.assertEqual(intervals.shape, (local_fine.NUM_RATIOS_VALUES.size, 3))
        np.testing.assert_array_equal(valid_counts, local_fine.NUM_BOOTSTRAP)


if __name__ == "__main__":
    unittest.main()
