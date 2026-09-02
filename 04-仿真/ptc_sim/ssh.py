"""Reusable clean-SSH and clean PTC--SSH mapping calculations."""

import numpy as np

from .constants import C_0, ETA_0
from .propagation import P_j


def _require_positive_finite(name, value):
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be positive and finite.")


def ssh_couplings(n_1, n_2):
    """Return fixed-convention intracell v and intercell w couplings."""
    _require_positive_finite("n_1", n_1)
    _require_positive_finite("n_2", n_2)
    denominator = n_1 + n_2
    return n_2 / denominator, n_1 / denominator


def ssh_bloch_hamiltonian(q, v, w):
    """Return the 2x2 clean SSH Bloch Hamiltonian at momentum q."""
    off_diagonal = v + w * np.exp(-1j * q)
    return np.array(
        [[0.0, off_diagonal], [np.conjugate(off_diagonal), 0.0]],
        dtype=complex,
    )


def ssh_bands(q, v, w):
    """Return the analytical lower and upper SSH bands."""
    band_magnitude = np.sqrt(v**2 + w**2 + 2.0 * v * w * np.cos(q))
    return -band_magnitude, band_magnitude


def calculate_tmm_mapping(n_1, n_2, t_bar, num_k=2001):
    """Map clean TMM data from k to the common SSH coordinates."""
    _require_positive_finite("n_1", n_1)
    _require_positive_finite("n_2", n_2)
    _require_positive_finite("t_bar", t_bar)
    if num_k < 3:
        raise ValueError("num_k must be at least 3.")

    tau_1 = n_1 * t_bar
    tau_2 = n_2 * t_bar
    theta = np.linspace(0.0, np.pi, num_k)
    k_values = theta / (C_0 * t_bar)
    trace_half = np.empty_like(theta)

    for index, k in enumerate(k_values):
        period_matrix = P_j(k, n_2, tau_2, C_0, ETA_0) @ P_j(
            k, n_1, tau_1, C_0, ETA_0
        )
        trace_half[index] = float(np.real(np.trace(period_matrix) / 2.0))

    lambda_from_k = np.cos(theta)
    tolerance = 50.0 * np.finfo(float).eps
    allowed_mask = np.abs(trace_half) <= 1.0 + tolerance
    q_from_tmm = np.full_like(theta, np.nan)
    q_from_tmm[allowed_mask] = np.arccos(
        np.clip(trace_half[allowed_mask], -1.0, 1.0)
    )

    v, w = ssh_couplings(n_1, n_2)
    trace_half_from_ssh = (
        lambda_from_k**2 - v**2 - w**2
    ) / (2.0 * v * w)

    return {
        "theta": theta,
        "k": k_values,
        "lambda": lambda_from_k,
        "trace_half": trace_half,
        "trace_half_from_ssh": trace_half_from_ssh,
        "allowed_mask": allowed_mask,
        "q": q_from_tmm,
    }


def winding_number(v, w, num_q=1601):
    """Compute the winding of z(q)=v+w*exp(iq) by phase increments."""
    if num_q < 5:
        raise ValueError("num_q must be at least 5.")
    if np.isclose(v, w, rtol=0.0, atol=100.0 * np.finfo(float).eps):
        raise ValueError("The winding number is undefined at v=w.")

    q = np.linspace(0.0, 2.0 * np.pi, num_q)
    winding_path = v + w * np.exp(1j * q)
    phase_increments = np.angle(winding_path[1:] / winding_path[:-1])
    winding_value = float(np.sum(phase_increments) / (2.0 * np.pi))
    return q, winding_path, winding_value


def build_open_ssh_hamiltonian(num_cells, v, w):
    """Build a finite SSH chain with no B_N to A_1 closing bond."""
    if not isinstance(num_cells, int) or num_cells < 2:
        raise ValueError("num_cells must be an integer of at least 2.")

    hamiltonian = np.zeros((2 * num_cells, 2 * num_cells), dtype=float)
    for cell in range(num_cells):
        a_site = 2 * cell
        b_site = a_site + 1
        hamiltonian[a_site, b_site] = v
        hamiltonian[b_site, a_site] = v
        if cell < num_cells - 1:
            next_a_site = a_site + 2
            hamiltonian[b_site, next_a_site] = w
            hamiltonian[next_a_site, b_site] = w
    return hamiltonian


def open_chain_data(num_cells, v, w):
    """Return spectrum and density of the closest-to-zero mode pair."""
    hamiltonian = build_open_ssh_hamiltonian(num_cells, v, w)
    eigenvalues, eigenvectors = np.linalg.eigh(hamiltonian)
    middle_pair = np.argsort(np.abs(eigenvalues))[:2]
    pair_vectors = eigenvectors[:, middle_pair]
    pair_density = np.sum(
        np.abs(pair_vectors.reshape(num_cells, 2, 2)) ** 2, axis=(1, 2)
    )
    pair_density /= np.sum(pair_density)

    Gamma = np.diag(np.tile([1.0, -1.0], num_cells))
    chiral_error = float(
        np.linalg.norm(
            Gamma @ hamiltonian @ Gamma + hamiltonian, ord="fro"
        )
    )
    pairing_error = float(
        np.max(np.abs(eigenvalues + eigenvalues[::-1]))
    )
    return {
        "hamiltonian": hamiltonian,
        "eigenvalues": eigenvalues,
        "eigenvectors": eigenvectors,
        "middle_pair": middle_pair,
        "pair_density": pair_density,
        "chiral_error": chiral_error,
        "pairing_error": pairing_error,
    }
