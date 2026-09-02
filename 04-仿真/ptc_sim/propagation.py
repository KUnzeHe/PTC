"""Temporal-layer propagation and independent Maxwell ODE checks."""

import numpy as np
from scipy.integrate import solve_ivp

from .constants import C_0, ETA_0


def _validate_layer_parameters(k, n_j, tau_j, c_0, eta_0):
    """Reject non-physical or non-finite layer parameters."""
    values = {
        "k": k,
        "n_j": n_j,
        "tau_j": tau_j,
        "c_0": c_0,
        "eta_0": eta_0,
    }
    for name, value in values.items():
        if not np.isfinite(value):
            raise ValueError(f"{name} must be finite.")
    if n_j <= 0:
        raise ValueError("Refractive index n_j must be positive.")
    if c_0 <= 0:
        raise ValueError("Vacuum light speed c_0 must be positive.")
    if eta_0 <= 0:
        raise ValueError("Vacuum impedance eta_0 must be positive.")


def theta_j(k, n_j, tau_j, c_0=C_0):
    """Return the temporal-layer phase theta = k*c*tau/n."""
    _validate_layer_parameters(k, n_j, tau_j, c_0, ETA_0)
    return k * c_0 * tau_j / n_j


def P_j(k, n_j, tau_j, c_0=C_0, eta_0=ETA_0):
    """Return the forward-time propagation matrix in the (D, B) basis."""
    _validate_layer_parameters(k, n_j, tau_j, c_0, eta_0)
    theta = k * c_0 * tau_j / n_j
    cos_theta = np.cos(theta)
    sin_theta = np.sin(theta)
    return np.array(
        [
            [cos_theta, -1j * (n_j / eta_0) * sin_theta],
            [-1j * (eta_0 / n_j) * sin_theta, cos_theta],
        ],
        dtype=complex,
    )


layer_propagator = P_j


def next_layer(d_0, b_0, k, n_j, tau_j, c_0=C_0, eta_0=ETA_0):
    """Propagate one state through one constant-index temporal layer."""
    state_0 = np.asarray([d_0, b_0], dtype=complex)
    return tuple(P_j(k, n_j, tau_j, c_0, eta_0) @ state_0)


def multi_layer(d_0, b_0, layers, k, c_0=C_0, eta_0=ETA_0):
    """Propagate through layers listed chronologically as (n_j, tau_j)."""
    state = np.asarray([d_0, b_0], dtype=complex)
    for n_j, tau_j in layers:
        state = P_j(k, n_j, tau_j, c_0, eta_0) @ state
    return tuple(state)


propagate_sequence = multi_layer


def clean_ptc_dispersion(
    n_1,
    n_2,
    t_bar,
    normalized_k_max=5.2,
    num_k=2001,
):
    """Calculate the clean two-layer PTC Floquet dispersion and k-gap."""
    for name, value in {"n_1": n_1, "n_2": n_2, "t_bar": t_bar}.items():
        if not np.isfinite(value) or value <= 0.0:
            raise ValueError(f"{name} must be positive and finite.")
    if not np.isfinite(normalized_k_max) or normalized_k_max <= 0.0:
        raise ValueError("normalized_k_max must be positive and finite.")
    if not isinstance(num_k, int) or num_k < 3:
        raise ValueError("num_k must be an integer of at least 3.")

    tau_1 = n_1 * t_bar
    tau_2 = n_2 * t_bar
    normalized_k_values = np.linspace(0.0, normalized_k_max, num_k)
    k_values = normalized_k_values * np.pi / (2.0 * C_0 * t_bar)
    cos_omega_t = np.empty(num_k)

    for index, k in enumerate(k_values):
        period_matrix = P_j(k, n_2, tau_2) @ P_j(k, n_1, tau_1)
        cos_omega_t[index] = np.real(np.trace(period_matrix) / 2.0)

    allowed_mask = np.abs(cos_omega_t) <= 1.0
    k_gap_mask = ~allowed_mask
    normalized_frequency = np.full(num_k, np.nan)
    normalized_frequency[allowed_mask] = (
        np.arccos(np.clip(cos_omega_t[allowed_mask], -1.0, 1.0))
        / (2.0 * np.pi)
    )
    return (
        normalized_k_values,
        normalized_frequency,
        cos_omega_t,
        k_gap_mask,
    )


def maxwell_generator(k, n_j, c_0=C_0, eta_0=ETA_0):
    """Return A in d(D, B)^T/dt = A(D, B)^T."""
    _validate_layer_parameters(k, n_j, 0.0, c_0, eta_0)
    return -1j * k * np.array(
        [
            [0.0, c_0 / eta_0],
            [eta_0 * c_0 / n_j**2, 0.0],
        ],
        dtype=complex,
    )


def ode_trajectory(
    d_0,
    b_0,
    k,
    n_j,
    times,
    c_0=C_0,
    eta_0=ETA_0,
    rtol=1e-11,
    atol=1e-13,
):
    """Integrate the Maxwell ODE once and return requested states."""
    times = np.asarray(times, dtype=float)
    if times.ndim != 1 or times.size == 0:
        raise ValueError("times must be a non-empty one-dimensional array.")
    if not np.all(np.isfinite(times)):
        raise ValueError("times must contain only finite values.")
    if times[0] != 0.0:
        raise ValueError("times must start at 0.")
    if np.any(np.diff(times) < 0.0):
        raise ValueError("times must be non-decreasing.")

    state_0 = np.asarray([d_0, b_0], dtype=complex)
    if times[-1] == 0.0:
        return np.repeat(state_0[:, None], times.size, axis=1)

    generator = maxwell_generator(k, n_j, c_0, eta_0)
    solution = solve_ivp(
        lambda _time, state: generator @ state,
        (0.0, float(times[-1])),
        state_0,
        method="DOP853",
        t_eval=times,
        rtol=rtol,
        atol=atol,
    )
    if not solution.success:
        raise RuntimeError(f"ODE solve failed: {solution.message}")
    return np.asarray(solution.y, dtype=complex)


def next_layer_ode(
    d_0,
    b_0,
    k,
    n_j,
    tau_j,
    c_0=C_0,
    eta_0=ETA_0,
    rtol=1e-11,
    atol=1e-13,
):
    """Integrate the Maxwell ODE to the end of one temporal layer."""
    if tau_j < 0:
        raise ValueError("next_layer_ode expects a non-negative tau_j.")
    states = ode_trajectory(
        d_0,
        b_0,
        k,
        n_j,
        np.array([0.0, tau_j]),
        c_0,
        eta_0,
        rtol,
        atol,
    )
    return tuple(states[:, -1])


def matrix_trajectory(
    d_0,
    b_0,
    k,
    n_j,
    times,
    c_0=C_0,
    eta_0=ETA_0,
):
    """Evaluate the analytical propagation matrix at requested times."""
    state_0 = np.asarray([d_0, b_0], dtype=complex)
    return np.column_stack(
        [P_j(k, n_j, time, c_0, eta_0) @ state_0 for time in times]
    )


def normalized_states(states, n_j, eta_0=ETA_0):
    """Scale B so the two state components have comparable dimensions."""
    states = np.asarray(states, dtype=complex)
    normalized = states.copy()
    normalized[1] *= n_j / eta_0
    return normalized


def state_relative_errors(matrix_states, ode_states, n_j, eta_0=ETA_0):
    """Return a stable relative error for the normalized complete state."""
    matrix_normalized = normalized_states(matrix_states, n_j, eta_0)
    ode_normalized = normalized_states(ode_states, n_j, eta_0)
    differences = np.linalg.norm(matrix_normalized - ode_normalized, axis=0)
    reference_norms = np.linalg.norm(ode_normalized, axis=0)
    initial_scale = max(float(reference_norms[0]), 1.0)
    denominator_floor = np.finfo(float).eps * initial_scale
    return differences / np.maximum(reference_norms, denominator_floor)


def compare_methods(
    d_0,
    b_0,
    k,
    n_j,
    tau_j,
    c_0=C_0,
    eta_0=ETA_0,
    num_points=200,
):
    """Compare analytical and ODE trajectories throughout one layer."""
    if tau_j < 0:
        raise ValueError("compare_methods expects a non-negative tau_j.")
    if num_points < 2:
        raise ValueError("num_points must be at least 2.")

    times = np.linspace(0.0, tau_j, num_points)
    matrix_states = matrix_trajectory(
        d_0, b_0, k, n_j, times, c_0, eta_0
    )
    ode_states = ode_trajectory(
        d_0, b_0, k, n_j, times, c_0, eta_0
    )
    relative_errors = state_relative_errors(
        matrix_states, ode_states, n_j, eta_0
    )
    return times, matrix_states, ode_states, relative_errors


def propagation_regression_checks(
    d_0,
    b_0,
    k,
    n_j,
    tau_j,
    c_0=C_0,
    eta_0=ETA_0,
    num_points=200,
):
    """Run algebraic, composition, and independent ODE checks."""
    if tau_j <= 0:
        raise ValueError("regression checks expect a positive tau_j.")

    propagator = P_j(k, n_j, tau_j, c_0, eta_0)
    inverse_propagator = P_j(k, n_j, -tau_j, c_0, eta_0)
    first_duration = 0.37 * tau_j
    second_duration = tau_j - first_duration
    merged = (
        P_j(k, n_j, second_duration, c_0, eta_0)
        @ P_j(k, n_j, first_duration, c_0, eta_0)
    )

    _, _, _, relative_errors = compare_methods(
        d_0,
        b_0,
        k,
        n_j,
        tau_j,
        c_0,
        eta_0,
        num_points,
    )
    metrics = {
        "determinant_error": float(abs(np.linalg.det(propagator) - 1.0)),
        "inverse_error": float(
            np.linalg.norm(
                inverse_propagator @ propagator - np.eye(2), ord="fro"
            )
        ),
        "homogeneous_merge_error": float(
            np.linalg.norm(merged - propagator, ord="fro")
        ),
        "max_ode_relative_error": float(np.max(relative_errors)),
    }
    tolerances = {
        "determinant_error": 1e-12,
        "inverse_error": 1e-12,
        "homogeneous_merge_error": 1e-12,
        "max_ode_relative_error": 1e-9,
    }
    passed = {name: metrics[name] <= tolerances[name] for name in metrics}
    return metrics, tolerances, passed
