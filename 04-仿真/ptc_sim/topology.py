"""Minimal numerical checks for the Section 8 zero-mode criterion."""

import numpy as np


def _paired_couplings(v, w):
    """Return validated one-dimensional arrays of paired couplings."""
    v = np.asarray(v, dtype=float)
    w = np.asarray(w, dtype=float)
    if v.ndim != 1 or w.ndim != 1 or v.size == 0 or v.size != w.size:
        raise ValueError("v and w must be nonempty one-dimensional arrays of equal length.")
    if not np.all(np.isfinite(v)) or not np.all(np.isfinite(w)):
        raise ValueError("All couplings must be finite.")
    if np.any(v == 0.0) or np.any(w == 0.0):
        raise ValueError("All couplings must be nonzero.")
    return v, w


def gamma_N(v, w):
    """Calculate gamma_N = mean(log|v_n / w_n|)."""
    v, w = _paired_couplings(v, w)
    return float(np.mean(np.log(np.abs(v)) - np.log(np.abs(w))))


def finite_winding_number(v, w, bulk_fraction=0.5, return_local_marker=False):
    """Estimate the real-space winding from the bulk of an open chiral chain.

    ``v`` contains all intracell couplings and must be one element longer than
    ``w``.  The polar factor of ``T_dagger`` is used to evaluate the local form
    ``-diag(U^dagger [X, U])``.  Averaging only the centered bulk window avoids
    the compensating boundary contribution that makes the full finite trace
    vanish.
    """
    v = np.asarray(v, dtype=float)
    w = np.asarray(w, dtype=float)
    if v.ndim != 1 or w.ndim != 1 or v.size != w.size + 1:
        raise ValueError("Open chains require len(v) = len(w) + 1.")
    if v.size < 4:
        raise ValueError("At least four unit cells are required.")
    if not np.all(np.isfinite(v)) or not np.all(np.isfinite(w)):
        raise ValueError("All couplings must be finite.")
    if np.any(v == 0.0) or np.any(w == 0.0):
        raise ValueError("All couplings must be nonzero.")
    if not np.isfinite(bulk_fraction) or not 0.0 < bulk_fraction < 1.0:
        raise ValueError("bulk_fraction must lie strictly between 0 and 1.")

    num_cells = v.size
    T_dagger = np.diag(v) + np.diag(w, k=1)
    left_vectors, _, right_vectors_dagger = np.linalg.svd(
        T_dagger, full_matrices=False
    )
    U = left_vectors @ right_vectors_dagger

    position = np.arange(num_cells, dtype=float)
    transported_position = np.sum(
        position[:, np.newaxis] * np.abs(U) ** 2,
        axis=0,
    )
    local_marker = position - transported_position

    bulk_size = max(1, int(np.floor(bulk_fraction * num_cells)))
    bulk_start = (num_cells - bulk_size) // 2
    bulk_stop = bulk_start + bulk_size
    winding = float(np.mean(local_marker[bulk_start:bulk_stop]))
    if return_local_marker:
        return winding, local_marker
    return winding


def build_imbalanced_chiral_hamiltonian(v, w):
    """Build the 2N+1 site chain with N+1 A sites and N B sites."""
    v, w = _paired_couplings(v, w)
    hamiltonian = np.zeros((2 * v.size + 1, 2 * v.size + 1), dtype=float)
    for n, (v_n, w_n) in enumerate(zip(v, w)):
        a_n = 2 * n
        b_n = a_n + 1
        a_next = a_n + 2
        hamiltonian[a_n, b_n] = hamiltonian[b_n, a_n] = v_n
        hamiltonian[b_n, a_next] = hamiltonian[a_next, b_n] = w_n
    return hamiltonian


def analyze_section8_zero_mode(v, w):
    """Solve the exact zero mode and compare its decay with gamma_N."""
    v, w = _paired_couplings(v, w)
    gamma = gamma_N(v, w)
    hamiltonian = build_imbalanced_chiral_hamiltonian(v, w)
    eigenvalues, eigenvectors = np.linalg.eigh(hamiltonian)
    zero_index = int(np.argmin(np.abs(eigenvalues)))
    zero_eigenvalue = float(eigenvalues[zero_index])
    zero_mode = eigenvectors[:, zero_index]
    a_amplitude = zero_mode[0::2]
    b_amplitude = zero_mode[1::2]

    recurrence = v * a_amplitude[:-1] + w * a_amplitude[1:]
    cell_index = np.arange(a_amplitude.size, dtype=float)
    absolute_a = np.abs(a_amplitude)
    fit_mask = absolute_a > np.max(absolute_a) * 1e-12
    slope, intercept = np.polyfit(
        cell_index[fit_mask], np.log(absolute_a[fit_mask]), 1
    )

    return {
        "hamiltonian": hamiltonian,
        "eigenvalues": eigenvalues,
        "zero_eigenvalue": zero_eigenvalue,
        "zero_mode": zero_mode,
        "a_amplitude": a_amplitude,
        "b_amplitude": b_amplitude,
        "gamma_N": gamma,
        "fit_slope": float(slope),
        "fit_intercept": float(intercept),
        "xi_fit": float(1.0 / abs(slope)),
        "xi_from_gamma": float(1.0 / abs(gamma)),
        "b_weight": float(np.sum(np.abs(b_amplitude) ** 2)),
        "recurrence_error": float(np.max(np.abs(recurrence))),
        "eigenvalue_residual": float(
            np.linalg.norm(hamiltonian @ zero_mode - zero_eigenvalue * zero_mode)
        ),
    }
