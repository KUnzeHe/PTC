"""DTL-oriented design helpers for binary-disordered temporal interfaces.

The routines in this module remain device-agnostic: refractive indices are
effective indices calibrated from a DTL, while layer durations enforce the
equal-optical-time condition required by the exact chiral mapping.
"""

import numpy as np

from .constants import C_0
from .mapping import build_generalized_problem


def binary_gamma_infinite(index_ratio, disorder_strength):
    """Return the thermodynamic binary-disorder Lyapunov exponent.

    The formula applies to fixed internal layers and equiprobable external
    levels ``n_2 = n_2_mean * (1 +/- W)``.
    """
    if not np.isfinite(index_ratio) or index_ratio <= 0.0:
        raise ValueError("index_ratio must be positive and finite.")
    if (
        not np.isfinite(disorder_strength)
        or not 0.0 <= disorder_strength < 1.0
    ):
        raise ValueError("disorder_strength must satisfy 0 <= W < 1.")
    return float(
        np.log(index_ratio)
        + 0.5 * np.log1p(-(disorder_strength**2))
    )


def binary_critical_disorder(index_ratio):
    """Return the binary-disorder transition W_c for a clean trivial parent."""
    if not np.isfinite(index_ratio) or index_ratio < 1.0:
        raise ValueError("index_ratio must be finite and at least one.")
    return float(np.sqrt(1.0 - index_ratio**-2))


def same_parent_balanced_design(disorder_strength):
    """Balance the clean-left and disordered-right localization lengths.

    For a clean parent on the left and its binary-disordered continuation on
    the right, the optimum minimizes the larger of the two asymptotic decay
    lengths by choosing ``ln(R) = -ln(1-W^2)/4``.
    """
    if (
        not np.isfinite(disorder_strength)
        or not 0.0 < disorder_strength < 1.0
    ):
        raise ValueError("disorder_strength must satisfy 0 < W < 1.")
    log_contrast = -0.25 * np.log1p(-(disorder_strength**2))
    index_ratio = float(np.exp(log_contrast))
    gamma_left = float(log_contrast)
    gamma_right = float(-log_contrast)
    localization_length = float(1.0 / log_contrast)
    return {
        "index_ratio": index_ratio,
        "gamma_left": gamma_left,
        "gamma_right": gamma_right,
        "localization_length": localization_length,
    }


def _balanced_binary_signs(size, rng):
    """Return a shuffled binary pattern with minimal finite-size imbalance."""
    signs = np.ones(size, dtype=float)
    signs[: size // 2] = -1.0
    if size % 2:
        signs[-1] = rng.choice((-1.0, 1.0))
    rng.shuffle(signs)
    return signs


def build_binary_interface_layers(
    left_cells,
    right_cells,
    n_1,
    n_2_left,
    n_2_right_mean,
    disorder_strength,
    t_bar,
    random_seed=20260829,
    balanced_pattern=False,
):
    """Build a clean-left/binary-right temporal domain-wall sequence.

    The physical layer order is ``n_2[0], n_1[0], ..., n_1[-1], n_2[-1]``.
    ``left_cells`` clean pairs are followed by ``right_cells`` disordered
    pairs. All durations obey ``tau_j / n_j = t_bar`` exactly. Independent
    Bernoulli sampling is the default; ``balanced_pattern=True`` instead
    conditions the finite sequence to contain nearly equal counts of both
    states and therefore must not be described as i.i.d.
    """
    for name, value in {
        "left_cells": left_cells,
        "right_cells": right_cells,
    }.items():
        if not isinstance(value, int) or value < 4:
            raise ValueError(f"{name} must be an integer of at least four.")
    for name, value in {
        "n_1": n_1,
        "n_2_left": n_2_left,
        "n_2_right_mean": n_2_right_mean,
        "t_bar": t_bar,
    }.items():
        if not np.isfinite(value) or value <= 0.0:
            raise ValueError(f"{name} must be positive and finite.")
    if (
        not np.isfinite(disorder_strength)
        or not 0.0 <= disorder_strength < 1.0
    ):
        raise ValueError("disorder_strength must satisfy 0 <= W < 1.")

    num_cells = left_cells + right_cells
    n_1_layers = np.full(num_cells, n_1, dtype=float)
    n_2_layers = np.empty(num_cells + 1, dtype=float)
    n_2_layers[:left_cells] = n_2_left

    rng = np.random.default_rng(random_seed)
    right_size = right_cells + 1
    if balanced_pattern:
        binary_signs = _balanced_binary_signs(right_size, rng)
    else:
        binary_signs = rng.choice((-1.0, 1.0), size=right_size)
    n_2_layers[left_cells:] = n_2_right_mean * (
        1.0 + disorder_strength * binary_signs
    )

    tau_1 = t_bar * n_1_layers
    tau_2 = t_bar * n_2_layers
    n_layers = np.empty(2 * num_cells + 1, dtype=float)
    tau_layers = np.empty_like(n_layers)
    n_layers[0::2] = n_2_layers
    n_layers[1::2] = n_1_layers
    tau_layers[0::2] = tau_2
    tau_layers[1::2] = tau_1
    return {
        "n_1": n_1_layers,
        "n_2": n_2_layers,
        "tau_1": tau_1,
        "tau_2": tau_2,
        "n_layers": n_layers,
        "tau_layers": tau_layers,
        "binary_signs": binary_signs,
        "balanced_pattern": bool(balanced_pattern),
        "left_cells": left_cells,
        "right_cells": right_cells,
        "interface_site": 2 * left_cells - 1,
    }


def general_recurrence_operator(n_layers, tau_layers, k, c_0=C_0):
    """Construct the interface recurrence for arbitrary layer phases.

    The returned normalized operator equals ``H_eff`` at the chiral design
    point ``theta_j = pi/2``. Away from that point its diagonal quantifies the
    leading chiral-symmetry breaking caused by duration errors.
    """
    n_layers = np.asarray(n_layers, dtype=float)
    tau_layers = np.asarray(tau_layers, dtype=float)
    if (
        n_layers.ndim != 1
        or tau_layers.ndim != 1
        or n_layers.size != tau_layers.size
        or n_layers.size < 3
    ):
        raise ValueError("n_layers and tau_layers must be equal 1D arrays.")
    if not np.all(np.isfinite(n_layers)) or np.any(n_layers <= 0.0):
        raise ValueError("n_layers must contain positive finite values.")
    if not np.all(np.isfinite(tau_layers)) or np.any(tau_layers <= 0.0):
        raise ValueError("tau_layers must contain positive finite values.")
    if not np.isfinite(k) or k <= 0.0:
        raise ValueError("k must be positive and finite.")
    if not np.isfinite(c_0) or c_0 <= 0.0:
        raise ValueError("c_0 must be positive and finite.")

    theta = k * c_0 * tau_layers / n_layers
    sin_theta = np.sin(theta)
    if np.any(np.abs(sin_theta) < 1e-10):
        raise ValueError("Layer phase is too close to a recurrence singularity.")
    g = 1.0 / (n_layers * sin_theta)
    normalization = g[:-1] + g[1:]
    if np.any(normalization <= 0.0):
        raise ValueError("Positive recurrence normalization is required.")

    num_interfaces = n_layers.size - 1
    raw_operator = np.zeros((num_interfaces, num_interfaces), dtype=float)
    raw_operator[np.diag_indices(num_interfaces)] = -(
        g[:-1] * np.cos(theta[:-1])
        + g[1:] * np.cos(theta[1:])
    )
    interface_index = np.arange(num_interfaces - 1)
    raw_operator[interface_index, interface_index + 1] = g[1:-1]
    raw_operator[interface_index + 1, interface_index] = g[1:-1]

    inverse_sqrt = 1.0 / np.sqrt(normalization)
    normalized_operator = (
        inverse_sqrt[:, np.newaxis]
        * raw_operator
        * inverse_sqrt[np.newaxis, :]
    )
    chiral_sign = np.where(np.arange(num_interfaces) % 2 == 0, 1.0, -1.0)
    chiral_residual = (
        chiral_sign[:, np.newaxis]
        * normalized_operator
        * chiral_sign[np.newaxis, :]
        + normalized_operator
    )
    operator_norm = max(
        float(np.linalg.norm(normalized_operator, ord="fro")),
        np.finfo(float).eps,
    )
    return {
        "theta": theta,
        "g": g,
        "normalization": normalization,
        "raw_operator": raw_operator,
        "operator": normalized_operator,
        "chiral_error_relative": float(
            np.linalg.norm(chiral_residual, ord="fro") / operator_norm
        ),
        "max_diagonal": float(np.max(np.abs(np.diag(normalized_operator)))),
    }


def analyze_interface_operator(hamiltonian, interface_site, pair_size=2):
    """Resolve an interface-localized state from a near-zero modal subspace."""
    hamiltonian = np.asarray(hamiltonian, dtype=float)
    if (
        hamiltonian.ndim != 2
        or hamiltonian.shape[0] != hamiltonian.shape[1]
        or hamiltonian.shape[0] < 4
    ):
        raise ValueError("hamiltonian must be a square matrix of size >= 4.")
    if not np.all(np.isfinite(hamiltonian)):
        raise ValueError("hamiltonian must contain only finite values.")
    if not np.allclose(hamiltonian, hamiltonian.T, atol=1e-12):
        raise ValueError("hamiltonian must be symmetric.")
    num_sites = hamiltonian.shape[0]
    if not isinstance(interface_site, int) or not 0 <= interface_site < num_sites:
        raise ValueError("interface_site is outside the mapped chain.")
    if not isinstance(pair_size, int) or not 2 <= pair_size < num_sites:
        raise ValueError("pair_size must lie between two and num_sites - 1.")

    eigenvalues, eigenvectors = np.linalg.eigh(hamiltonian)
    near_zero_indices = np.argsort(np.abs(eigenvalues))[:pair_size]
    near_zero_basis = eigenvectors[:, near_zero_indices]
    position = np.arange(num_sites, dtype=float)
    projected_position = (
        near_zero_basis.T @ (position[:, np.newaxis] * near_zero_basis)
    )
    _, localization_rotation = np.linalg.eigh(projected_position)
    localized_modes = near_zero_basis @ localization_rotation
    localized_density = np.abs(localized_modes) ** 2
    centers = position @ localized_density
    selected = int(np.argmin(np.abs(centers - interface_site)))
    mode = localized_modes[:, selected]
    density = localized_density[:, selected]
    energy_expectation = float(mode @ hamiltonian @ mode)
    residual = float(
        np.linalg.norm(hamiltonian @ mode - energy_expectation * mode)
    )
    window_radius = max(4, num_sites // 32)
    window_start = max(0, interface_site - window_radius)
    window_stop = min(num_sites, interface_site + window_radius + 1)
    a_weight = float(np.sum(density[0::2]))
    b_weight = float(np.sum(density[1::2]))
    return {
        "eigenvalues": eigenvalues,
        "near_zero_indices": near_zero_indices,
        "near_zero_eigenvalues": eigenvalues[near_zero_indices],
        "localized_modes": localized_modes,
        "localized_centers": centers,
        "selected_mode": selected,
        "mode": mode,
        "density": density,
        "center": float(centers[selected]),
        "ipr": float(np.sum(density**2)),
        "interface_weight": float(np.sum(density[window_start:window_stop])),
        "sublattice_polarization": a_weight - b_weight,
        "energy_expectation": energy_expectation,
        "eigenstate_residual": residual,
        "pair_splitting": float(
            np.max(np.abs(eigenvalues[near_zero_indices]))
        ),
    }


def analyze_interface_mode(n_1, n_2, interface_site, pair_size=2):
    """Resolve the ideal interface mode of the exactly mapped PTC chain."""
    mapping = build_generalized_problem(n_1, n_2)
    results = analyze_interface_operator(
        mapping["H_eff"], interface_site, pair_size
    )
    results["mapping"] = mapping
    return results
