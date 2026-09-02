"""Exact mapping from a disordered chiral PTC to a Hermitian SSH chain."""

import numpy as np
from scipy.linalg import eigh


def _coupling_data(n_1, n_2):
    """Validate layer sequences and return the Section 7 coupling data."""
    n_1 = np.asarray(n_1, dtype=float)
    n_2 = np.asarray(n_2, dtype=float)
    if n_1.ndim != 1 or n_2.ndim != 1:
        raise ValueError("n_1 and n_2 must be one-dimensional arrays.")
    if n_2.size != n_1.size + 1:
        raise ValueError("N cells require N values in n_1 and N+1 in n_2.")
    if not np.all(np.isfinite(n_1)) or not np.all(np.isfinite(n_2)):
        raise ValueError("All refractive indices must be finite.")
    if np.any(n_1 <= 0.0) or np.any(n_2 <= 0.0):
        raise ValueError("All refractive indices must be positive.")

    num_cells = n_1.size
    n_j = np.empty(2 * num_cells + 1, dtype=float)
    n_j[0::2] = n_2
    n_j[1::2] = n_1
    r_j = 1.0 / n_j
    s_j = r_j[:-1] + r_j[1:]
    r_1 = 1.0 / n_1
    r_2 = 1.0 / n_2
    s_A = s_j[0::2]
    s_B = s_j[1::2]
    v = r_1 / np.sqrt(s_A * s_B)
    w = r_2[1:-1] / np.sqrt(s_B[:-1] * s_A[1:])
    return {
        "n_1": n_1,
        "n_2": n_2,
        "n_j": n_j,
        "r_j": r_j,
        "s_j": s_j,
        "r_1": r_1,
        "r_2": r_2,
        "s_A": s_A,
        "s_B": s_B,
        "v": v,
        "w": w,
    }


def effective_couplings(n_1, n_2):
    """Return only v_n and w_n without constructing full matrices."""
    data = _coupling_data(n_1, n_2)
    return data["v"], data["w"]


def build_generalized_problem(n_1, n_2):
    """Construct K, S and H_eff in the order A_1, B_1, ..., A_N, B_N."""
    data = _coupling_data(n_1, n_2)
    num_cells = data["n_1"].size
    num_sites = 2 * num_cells
    n_j = data["n_j"]
    r_j = data["r_j"]
    s_j = data["s_j"]
    S = np.diag(s_j)

    K = np.zeros((num_sites, num_sites), dtype=float)
    site = np.arange(num_sites - 1)
    K[site, site + 1] = r_j[1:-1]
    K[site + 1, site] = r_j[1:-1]

    inverse_sqrt_s = 1.0 / np.sqrt(s_j)
    H_eff = (
        inverse_sqrt_s[:, np.newaxis]
        * K
        * inverse_sqrt_s[np.newaxis, :]
    )

    return {
        "n_j": n_j,
        "r_j": r_j,
        "s_j": s_j,
        "r_1": data["r_1"],
        "r_2": data["r_2"],
        "s_A": data["s_A"],
        "s_B": data["s_B"],
        "v": data["v"],
        "w": data["w"],
        "K": K,
        "S": S,
        "H_eff": H_eff,
    }


def restore_physical_field(psi, s_j):
    """Restore physical electric displacement D = psi / sqrt(s)."""
    psi = np.asarray(psi)
    s_j = np.asarray(s_j, dtype=float)
    if psi.shape[0] != s_j.size:
        raise ValueError("psi and s_j must have the same leading size.")
    if not np.all(np.isfinite(s_j)) or np.any(s_j <= 0.0):
        raise ValueError("s_j must contain positive finite values.")
    reshape = (s_j.size,) + (1,) * (psi.ndim - 1)
    return psi / np.sqrt(s_j.reshape(reshape))


def external_layer_perturbation(
    num_cells,
    n_1_0,
    n_2_0,
    perturbed_external_layer,
    perturbation_fraction,
):
    """Return effective-bond changes caused by one external-layer change."""
    if not isinstance(num_cells, int) or num_cells < 2:
        raise ValueError("num_cells must be an integer of at least 2.")
    if not 0 <= perturbed_external_layer <= num_cells:
        raise ValueError(
            "perturbed_external_layer must lie between 0 and num_cells."
        )
    for name, value in {"n_1_0": n_1_0, "n_2_0": n_2_0}.items():
        if not np.isfinite(value) or value <= 0.0:
            raise ValueError(f"{name} must be positive and finite.")
    if not np.isfinite(perturbation_fraction) or perturbation_fraction <= -1.0:
        raise ValueError("perturbation_fraction must be finite and greater than -1.")

    n_1_clean = np.full(num_cells, n_1_0, dtype=float)
    n_2_clean = np.full(num_cells + 1, n_2_0, dtype=float)
    n_2_perturbed = n_2_clean.copy()
    n_2_perturbed[perturbed_external_layer] *= 1.0 + perturbation_fraction

    clean_mapping = build_generalized_problem(n_1_clean, n_2_clean)
    perturbed_mapping = build_generalized_problem(
        n_1_clean, n_2_perturbed
    )
    clean_couplings = np.empty(2 * num_cells - 1, dtype=float)
    perturbed_couplings = np.empty(2 * num_cells - 1, dtype=float)
    clean_couplings[0::2] = clean_mapping["v"]
    clean_couplings[1::2] = clean_mapping["w"]
    perturbed_couplings[0::2] = perturbed_mapping["v"]
    perturbed_couplings[1::2] = perturbed_mapping["w"]

    bond_labels = []
    for cell in range(1, num_cells + 1):
        bond_labels.append(rf"$v_{{{cell}}}$")
        if cell < num_cells:
            bond_labels.append(rf"$w_{{{cell}}}$")
    return {
        "n_1_clean": n_1_clean,
        "n_2_clean": n_2_clean,
        "n_2_perturbed": n_2_perturbed,
        "perturbed_external_layer": perturbed_external_layer,
        "bond_labels": bond_labels,
        "clean_couplings": clean_couplings,
        "perturbed_couplings": perturbed_couplings,
    }


def solve_and_check_mapping(mapping):
    """Solve both mapped eigenproblems and return structural errors."""
    K = mapping["K"]
    S = mapping["S"]
    H_eff = mapping["H_eff"]
    s_j = mapping["s_j"]
    num_sites = H_eff.shape[0]

    eigenvalues_generalized, D_generalized = eigh(K, S)
    eigenvalues_effective, psi = np.linalg.eigh(H_eff)
    Gamma = np.diag(np.where(np.arange(num_sites) % 2 == 0, 1.0, -1.0))

    row, column = np.indices(H_eff.shape)
    long_range_mask = np.abs(row - column) > 1
    A_sites = np.arange(0, num_sites, 2)
    B_sites = np.arange(1, num_sites, 2)
    coupling_error = float(
        max(
            np.max(np.abs(H_eff[A_sites, B_sites] - mapping["v"])),
            np.max(
                np.abs(
                    H_eff[B_sites[:-1], A_sites[1:]] - mapping["w"]
                )
            ),
        )
    )

    selected_mode = int(np.argmin(np.abs(eigenvalues_effective)))
    selected_eigenvalue = float(eigenvalues_effective[selected_mode])
    psi_mode = psi[:, selected_mode]
    D_mode = restore_physical_field(psi_mode, s_j)
    D_reference = D_generalized[:, selected_mode].copy()
    if np.dot(D_reference, S @ D_mode) < 0.0:
        D_reference *= -1.0

    metrics = {
        "symmetry_error": float(
            np.linalg.norm(H_eff - H_eff.T, ord="fro")
        ),
        "zero_diagonal_error": float(np.max(np.abs(np.diag(H_eff)))),
        "long_range_error": float(np.max(np.abs(H_eff[long_range_mask]))),
        "coupling_error": coupling_error,
        "chiral_error": float(
            np.linalg.norm(Gamma @ H_eff @ Gamma + H_eff, ord="fro")
        ),
        "pairing_error": float(
            np.max(
                np.abs(eigenvalues_effective + eigenvalues_effective[::-1])
            )
        ),
        "eigenvalue_error": float(
            np.max(
                np.abs(eigenvalues_generalized - eigenvalues_effective)
            )
        ),
        "generalized_residual": float(
            np.linalg.norm(
                K @ D_mode - selected_eigenvalue * S @ D_mode
            )
        ),
        "field_reconstruction_error": float(
            np.linalg.norm(D_reference - D_mode)
        ),
    }
    return {
        "eigenvalues_generalized": eigenvalues_generalized,
        "eigenvalues_effective": eigenvalues_effective,
        "selected_mode": selected_mode,
        "selected_eigenvalue": selected_eigenvalue,
        "psi_mode": psi_mode,
        "D_mode": D_mode,
        "metrics": metrics,
    }
