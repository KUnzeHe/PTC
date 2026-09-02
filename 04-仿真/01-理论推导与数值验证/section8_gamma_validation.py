"""Minimal numerical acceptance test for Section 8 of the theory document."""

import sys
from pathlib import Path

SIMULATION_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SIMULATION_DIR))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import ptc_sim as sim


NUM_STEPS = 30
OUTPUT_FIGURE = sim.result_path(
    "theory_validation", "section8_gamma_validation.png"
)
OUTPUT_DATA = sim.result_path("theory_validation", "section8_gamma_validation.npz")


def constant_case(v_value, w_value):
    """Analyze one constant-coupling chain."""
    v = np.full(NUM_STEPS, v_value, dtype=float)
    w = np.full(NUM_STEPS, w_value, dtype=float)
    return sim.analyze_section8_zero_mode(v, w)


def check_case(result, expected_sign):
    """Apply the minimal Section 8 numerical acceptance criteria."""
    if expected_sign * result["gamma_N"] <= 0.0:
        raise AssertionError("gamma_N has the wrong sign.")
    if abs(result["zero_eigenvalue"]) > 1e-12:
        raise AssertionError("The imbalanced chain lost its zero mode.")
    if result["recurrence_error"] > 1e-12:
        raise AssertionError("The numerical zero mode violates the recursion.")
    if result["b_weight"] > 1e-20:
        raise AssertionError("The zero mode has unexpected B-sublattice weight.")
    np.testing.assert_allclose(
        result["fit_slope"], result["gamma_N"], atol=1e-10
    )
    np.testing.assert_allclose(
        result["xi_fit"], result["xi_from_gamma"], rtol=1e-9
    )


def print_result(name, result):
    """Print the quantities used in the acceptance decision."""
    print(name)
    print(f"  gamma_N             = {result['gamma_N']:.12f}")
    print(f"  fitted slope        = {result['fit_slope']:.12f}")
    print(f"  zero eigenvalue     = {result['zero_eigenvalue']:.3e}")
    print(f"  recurrence error    = {result['recurrence_error']:.3e}")
    print(f"  B-sublattice weight = {result['b_weight']:.3e}")
    print(f"  xi_fit              = {result['xi_fit']:.12f}")
    print(f"  1/|gamma_N|         = {result['xi_from_gamma']:.12f}")


def plot_results(topological, trivial):
    """Plot the logarithmic A-sublattice profiles and fitted slopes."""
    figure, axes = plt.subplots(1, 2, figsize=(9.2, 3.8), sharey=True)
    cases = [
        (axes[0], topological, r"$v=0.7, w=1.0, gamma_N<0$"),
        (axes[1], trivial, r"$v=1.0, w=0.7, gamma_N>0$"),
    ]
    for axis, result, title in cases:
        n = np.arange(result["a_amplitude"].size, dtype=float)
        log_amplitude = np.log(np.abs(result["a_amplitude"]))
        fit = result["fit_intercept"] + result["fit_slope"] * n
        axis.plot(n, log_amplitude, "o", markersize=3.5, label=r"$ln|a_n|$")
        axis.plot(n, fit, "--", linewidth=1.5, label="linear fit")
        axis.set_xlabel("Cell index")
        axis.set_title(title)
        axis.grid(alpha=0.25)
        axis.legend()
    axes[0].set_ylabel(r"$ln|a_n|$")
    figure.tight_layout()
    figure.savefig(OUTPUT_FIGURE, dpi=180)
    plt.close(figure)


def main():
    topological = constant_case(v_value=0.7, w_value=1.0)
    trivial = constant_case(v_value=1.0, w_value=0.7)

    check_case(topological, expected_sign=-1)
    check_case(trivial, expected_sign=1)
    print_result("gamma_N < 0 case", topological)
    print_result("gamma_N > 0 case", trivial)
    plot_results(topological, trivial)

    np.savez(
        OUTPUT_DATA,
        num_steps=NUM_STEPS,
        gamma_topological=topological["gamma_N"],
        gamma_trivial=trivial["gamma_N"],
        eigenvalues_topological=topological["eigenvalues"],
        eigenvalues_trivial=trivial["eigenvalues"],
        zero_mode_topological=topological["zero_mode"],
        zero_mode_trivial=trivial["zero_mode"],
        xi_fit_topological=topological["xi_fit"],
        xi_expected_topological=topological["xi_from_gamma"],
        recurrence_error_topological=topological["recurrence_error"],
        recurrence_error_trivial=trivial["recurrence_error"],
    )
    print("All minimal Section 8 checks passed.")
    print(f"Figure: {OUTPUT_FIGURE.resolve()}")
    print(f"Data: {OUTPUT_DATA.resolve()}")


if __name__ == "__main__":
    main()
