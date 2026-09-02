"""Reproduce the clean chiral-PTC to SSH equivalence.

The script performs three independent checks for the unit-cell convention

    A_n --v-- B_n --w-- A_{n+1}.

It compares the TMM Floquet dispersion with the SSH bands, evaluates the
winding of z(q) = v + w exp(iq), and diagonalizes a finite open SSH chain.

Run from the project root with

    python "04-仿真/01-理论推导与数值验证/clean_ptc_ssh_equivalence.py"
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


# Yang et al. Figure 1(c): n_1 > n_2 is topological in this convention.
reference_n_1 = 4.0  # Reference refractive index of layer 1.
reference_n_2 = 2.0  # Reference refractive index of layer 2.
t_bar = 1e-15  # Common tau_j / n_j, in seconds.

num_k = 2001  # Number of k samples used by the TMM mapping.
num_q = 1601  # Number of q samples used by SSH calculations.
num_cells = 30  # Number of cells in the open SSH chain.

# Output file for the combined validation figure.
output_figure = sim.result_path("theory_validation", "clean_ptc_ssh_equivalence.png")

# Preserve the old script-level names for notebooks written before the
# package refactor. New task code should use ``sim.<function>`` directly.
ssh_couplings = sim.ssh_couplings
ssh_bloch_hamiltonian = sim.ssh_bloch_hamiltonian
ssh_bands = sim.ssh_bands
calculate_tmm_mapping = sim.calculate_tmm_mapping
winding_number = sim.winding_number
build_open_ssh_hamiltonian = sim.build_open_ssh_hamiltonian
open_chain_data = sim.open_chain_data


def plot_results(mapping, model_cases):
    """Plot only the three results needed for the clean-model baseline."""
    figure, axes = plt.subplots(1, 3, figsize=(12.0, 3.8))

    # 1. TMM points and analytical SSH bands in the same coordinates.
    dispersion_axis = axes[0]
    reference_case = model_cases[0]
    q_grid = np.linspace(-np.pi, np.pi, num_q)
    lower_band, upper_band = ssh_bands(
        q_grid, reference_case["v"], reference_case["w"]
    )
    dispersion_axis.plot(
        q_grid, upper_band, color="black", label="SSH"
    )
    dispersion_axis.plot(q_grid, lower_band, color="black")

    allowed_mask = mapping["allowed_mask"]
    q_from_tmm = mapping["q"][allowed_mask]
    lambda_from_tmm = mapping["lambda"][allowed_mask]
    dispersion_axis.scatter(
        np.concatenate([q_from_tmm, -q_from_tmm]),
        np.tile(lambda_from_tmm, 2),
        s=5,
        color="tab:orange",
        label="TMM",
    )
    dispersion_axis.set_xlabel(r"$q=\Omega T$")
    dispersion_axis.set_ylabel(r"$\lambda$")
    dispersion_axis.set_xticks([-np.pi, 0.0, np.pi])
    dispersion_axis.set_xticklabels([r"$-\pi$", "0", r"$\pi$"])
    dispersion_axis.set_title("TMM--SSH dispersion")
    dispersion_axis.legend(fontsize=8)

    # 2. Winding paths for the two index orderings.
    winding_axis = axes[1]
    colors = ["tab:blue", "tab:green"]
    for model_case, color in zip(model_cases, colors):
        winding_value = int(round(model_case["winding_number"]))
        winding_axis.plot(
            model_case["winding_path"].real,
            model_case["winding_path"].imag,
            color=color,
            label=(
                rf"$n_1={model_case['n_1']:g},n_2={model_case['n_2']:g}$: "
                rf"$\nu={winding_value}$"
            ),
        )
    winding_axis.scatter([0.0], [0.0], color="red", marker="x", s=35)
    winding_axis.axhline(0.0, color="0.75", linewidth=0.7)
    winding_axis.axvline(0.0, color="0.75", linewidth=0.7)
    winding_axis.set_aspect("equal", adjustable="box")
    winding_axis.set_xlabel(r"$\mathrm{Re}\,z$")
    winding_axis.set_ylabel(r"$\mathrm{Im}\,z$")
    winding_axis.set_title("Winding number")
    winding_axis.legend(fontsize=7)

    # 3. Open-boundary spectra for the same two cases.
    spectrum_axis = axes[2]
    for model_case, color in zip(model_cases, colors):
        eigenvalues = model_case["chain"]["eigenvalues"]
        spectrum_axis.scatter(
            np.arange(eigenvalues.size),
            eigenvalues,
            s=13,
            facecolors="none",
            edgecolors=color,
            label=(
                rf"$n_1={model_case['n_1']:g},"
                rf"n_2={model_case['n_2']:g}$"
            ),
        )
    spectrum_axis.axhline(0.0, color="0.65", linewidth=0.7)
    spectrum_axis.set_xlabel("Eigenvalue index")
    spectrum_axis.set_ylabel(r"$\lambda$")
    spectrum_axis.set_title("Open-boundary spectrum")
    spectrum_axis.legend(fontsize=7)

    for axis in axes:
        axis.grid(alpha=0.2)

    figure.tight_layout()
    figure.savefig(output_figure, dpi=180)
    plt.close(figure)


def run_regression_checks(mapping, model_cases):
    """Fail loudly if any clean-limit identity or topology label is wrong."""
    v, w = ssh_couplings(reference_n_1, reference_n_2)
    q_grid = np.linspace(-np.pi, np.pi, 301)
    analytical_lower, analytical_upper = ssh_bands(q_grid, v, w)
    numerical_bands = np.array(
        [
            np.linalg.eigvalsh(ssh_bloch_hamiltonian(q, v, w))
            for q in q_grid
        ]
    )

    metrics = {
        "tmm_ssh_identity_error": float(
            np.max(
                np.abs(
                    mapping["trace_half"] - mapping["trace_half_from_ssh"]
                )
            )
        ),
        "ssh_bloch_band_error": float(
            np.max(
                np.abs(
                    numerical_bands
                    - np.column_stack([analytical_lower, analytical_upper])
                )
            )
        ),
    }

    expected_windings = [1.0, 0.0]
    for model_case, expected in zip(model_cases, expected_windings):
        label = "topological" if expected == 1.0 else "trivial"
        metrics[f"{label}_winding_error"] = abs(
            model_case["winding_number"] - expected
        )
        metrics[f"{label}_chiral_error"] = model_case["chain"][
            "chiral_error"
        ]
        metrics[f"{label}_spectral_pairing_error"] = model_case["chain"][
            "pairing_error"
        ]
        metrics[f"{label}_minimum_abs_eigenvalue"] = float(
            np.min(np.abs(model_case["chain"]["eigenvalues"]))
        )

    if metrics["tmm_ssh_identity_error"] > 1e-12:
        raise AssertionError("TMM and SSH trace identities do not agree.")
    if metrics["ssh_bloch_band_error"] > 1e-12:
        raise AssertionError("Numerical and analytical SSH bands do not agree.")
    if metrics["topological_winding_error"] > 1e-12:
        raise AssertionError("n_1 > n_2 did not produce winding number 1.")
    if metrics["trivial_winding_error"] > 1e-12:
        raise AssertionError("n_1 < n_2 did not produce winding number 0.")
    if metrics["topological_chiral_error"] > 1e-12:
        raise AssertionError("The topological open chain lost chiral symmetry.")
    if metrics["trivial_chiral_error"] > 1e-12:
        raise AssertionError("The trivial open chain lost chiral symmetry.")
    if metrics["topological_minimum_abs_eigenvalue"] > 1e-8:
        raise AssertionError("The topological chain has no near-zero edge pair.")

    trivial_gap = abs(model_cases[1]["v"] - model_cases[1]["w"])
    if metrics["trivial_minimum_abs_eigenvalue"] <= trivial_gap:
        raise AssertionError("The trivial chain unexpectedly has an in-gap state.")

    return metrics


def main():
    mapping = calculate_tmm_mapping(reference_n_1, reference_n_2, t_bar)

    refractive_index_pairs = [
        (reference_n_1, reference_n_2),
        (reference_n_2, reference_n_1),
    ]
    model_cases = []
    for n_1, n_2 in refractive_index_pairs:
        v, w = ssh_couplings(n_1, n_2)
        _, winding_path, winding_value = winding_number(v, w)
        model_cases.append(
            {
                "n_1": n_1,
                "n_2": n_2,
                "v": v,
                "w": w,
                "winding_path": winding_path,
                "winding_number": winding_value,
                "chain": open_chain_data(num_cells, v, w),
            }
        )

    metrics = run_regression_checks(mapping, model_cases)
    plot_results(mapping, model_cases)

    print("Clean PTC--SSH checks passed.")
    for name, value in metrics.items():
        print(f"{name}: {value:.6e}")
    print(f"Figure: {output_figure.resolve()}")


if __name__ == "__main__":
    main()
