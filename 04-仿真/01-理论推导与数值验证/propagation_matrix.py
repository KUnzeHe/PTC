"""Run the single-layer propagation validation and produce its figure.

Reusable calculations live in :mod:`ptc_sim`. The imports below preserve the
old module-level API for existing notebooks while new code should prefer
``import ptc_sim as sim``.
"""

import sys
from pathlib import Path

SIMULATION_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SIMULATION_DIR))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import ptc_sim as sim
from ptc_sim import (  # Backward-compatible re-exports.
    C_0,
    ETA_0,
    P_j,
    compare_methods,
    matrix_trajectory,
    maxwell_generator,
    multi_layer,
    next_layer,
    next_layer_ode,
    normalized_states,
    ode_trajectory,
    state_relative_errors,
    theta_j,
)


regression_checks = sim.propagation_regression_checks


def plot_results(
    d_0,
    b_0,
    k,
    n_j,
    tau_j,
    c_0=C_0,
    eta_0=ETA_0,
    num_points=200,
    output_path=None,
):
    """Save the matrix/ODE trajectory and state-error comparison."""
    times, matrix_states, ode_states, relative_errors = sim.compare_methods(
        d_0,
        b_0,
        k,
        n_j,
        tau_j,
        c_0,
        eta_0,
        num_points,
    )
    matrix_normalized = sim.normalized_states(matrix_states, n_j, eta_0)
    ode_normalized = sim.normalized_states(ode_states, n_j, eta_0)
    output_path = (
        sim.result_path("theory_validation", "propagation_matrix_validation.png")
        if output_path is None
        else output_path
    )

    normalized_time = times / tau_j if tau_j > 0 else times
    figure, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)

    axes[0].plot(
        normalized_time,
        np.abs(matrix_normalized[0]),
        label="|D|, matrix",
    )
    axes[0].plot(
        normalized_time,
        np.abs(ode_normalized[0]),
        "--",
        label="|D|, ODE",
    )
    axes[0].set_ylabel("|D|")
    axes[0].set_title("Single temporal-layer propagation")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    axes[1].plot(
        normalized_time,
        np.abs(matrix_normalized[1]),
        label=r"$|nB/\eta_0|$, matrix",
    )
    axes[1].plot(
        normalized_time,
        np.abs(ode_normalized[1]),
        "--",
        label=r"$|nB/\eta_0|$, ODE",
    )
    axes[1].set_ylabel(r"$|nB/\eta_0|$")
    axes[1].legend()
    axes[1].grid(alpha=0.25)

    positive_errors = np.maximum(relative_errors, np.finfo(float).eps)
    axes[2].semilogy(
        normalized_time,
        positive_errors,
        color="tab:purple",
        label="normalized-state relative error",
    )
    axes[2].set_xlabel(r"Normalized time $t/\tau_j$")
    axes[2].set_ylabel("Relative error")
    axes[2].legend()
    axes[2].grid(alpha=0.25, which="both")

    figure.tight_layout()
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)
    return output_path


def main():
    """Run one visible example and fail if a regression check does not pass."""
    wavelength = 500e-9
    k = 2.0 * np.pi / wavelength
    n_j = 1.5
    tau_j = 1e-15
    d_0 = 1.0 + 0.2j
    b_0 = (ETA_0 / n_j) * (0.35 - 0.15j)

    metrics, tolerances, passed = sim.propagation_regression_checks(
        d_0, b_0, k, n_j, tau_j
    )
    output_path = plot_results(d_0, b_0, k, n_j, tau_j)

    print("Single-layer propagation-matrix validation")
    for name, value in metrics.items():
        status = "PASS" if passed[name] else "FAIL"
        print(
            f"  {status:4s}  {name}: {value:.3e} "
            f"(tolerance {tolerances[name]:.1e})"
        )
    print(f"  Figure: {output_path}")

    failed = [name for name, status in passed.items() if not status]
    if failed:
        raise SystemExit("Regression validation failed: " + ", ".join(failed))


if __name__ == "__main__":
    main()
