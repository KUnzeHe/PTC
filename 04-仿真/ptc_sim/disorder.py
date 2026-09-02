"""Reproducible refractive-index disorder generators."""

import numpy as np


def uniform_external_layers(num_cells, n_1_0, n_2_0, W, delta, t_bar):
    """Generate constant internal layers and uniformly modulated external layers."""
    if not isinstance(num_cells, int) or num_cells < 2:
        raise ValueError("num_cells must be an integer of at least 2.")
    for name, value in {
        "n_1_0": n_1_0,
        "n_2_0": n_2_0,
        "t_bar": t_bar,
    }.items():
        if not np.isfinite(value) or value <= 0.0:
            raise ValueError(f"{name} must be positive and finite.")
    if not np.isfinite(W) or not 0.0 <= W < 1.0:
        raise ValueError("W must satisfy 0 <= W < 1.")

    delta = np.asarray(delta, dtype=float)
    if delta.shape != (num_cells + 1,):
        raise ValueError("delta must contain num_cells + 1 values.")
    if not np.all(np.isfinite(delta)) or np.any(np.abs(delta) > 1.0):
        raise ValueError("delta must contain finite values in [-1, 1].")

    n_1 = np.full(num_cells, n_1_0, dtype=float)
    n_2 = n_2_0 * (1.0 + W * delta)
    tau_1 = t_bar * n_1
    tau_2 = t_bar * n_2
    return n_1, n_2, tau_1, tau_2


def generate_disordered_layers(
    num_cells,
    random_seed,
    n_1_0,
    n_2_0,
    disorder_fraction,
    t_bar,
):
    """Generate the two-sided random chain used by the mapping baseline."""
    if not isinstance(num_cells, int) or num_cells < 2:
        raise ValueError("num_cells must be an integer of at least 2.")
    for name, value in {
        "n_1_0": n_1_0,
        "n_2_0": n_2_0,
        "t_bar": t_bar,
    }.items():
        if not np.isfinite(value) or value <= 0.0:
            raise ValueError(f"{name} must be positive and finite.")
    if not np.isfinite(disorder_fraction) or not 0.0 <= disorder_fraction < 1.0:
        raise ValueError("disorder_fraction must satisfy 0 <= value < 1.")

    rng = np.random.default_rng(random_seed)
    n_1 = n_1_0 * (
        1.0 + disorder_fraction * rng.uniform(-1.0, 1.0, num_cells)
    )
    n_2 = n_2_0 * (
        1.0
        + disorder_fraction * rng.uniform(-1.0, 1.0, num_cells + 1)
    )
    tau_1 = t_bar * n_1
    tau_2 = t_bar * n_2
    return n_1, n_2, tau_1, tau_2
