"""Validate the exact mapping from a disordered chiral PTC to SSH.

Reusable disorder and mapping calculations live in :mod:`ptc_sim`; this
script retains only the baseline parameters, regression policy, plotting,
and result serialization.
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


num_cells = 8
random_seed = 20260807
t_bar = 1e-15
n_1_0 = 2.0
n_2_0 = 2.1
disorder_fraction = 0.18
local_perturbation_fraction = 0.20

output_figure = sim.result_path(
    "theory_validation", "disordered_ptc_ssh_mapping.png"
)
output_data = sim.result_path(
    "theory_validation", "disordered_ptc_ssh_mapping.npz"
)


def generate_disordered_layers(
    num_cells=num_cells,
    random_seed=random_seed,
):
    """Compatibility wrapper for the baseline's fixed default parameters."""
    return sim.generate_disordered_layers(
        num_cells=num_cells,
        random_seed=random_seed,
        n_1_0=n_1_0,
        n_2_0=n_2_0,
        disorder_fraction=disorder_fraction,
        t_bar=t_bar,
    )


build_generalized_problem = sim.build_generalized_problem
solve_and_check = sim.solve_and_check_mapping


def calculate_local_perturbation(num_cells=num_cells):
    """Run the shared perturbation calculation with baseline parameters."""
    perturbed_external_layer = num_cells // 2
    return sim.external_layer_perturbation(
        num_cells=num_cells,
        n_1_0=n_1_0,
        n_2_0=n_2_0,
        perturbed_external_layer=perturbed_external_layer,
        perturbation_fraction=local_perturbation_fraction,
    )


def plot_results(mapping, results, perturbation):
    """Plot the matrix, spectra, and local correlated coupling response."""
    H_eff = mapping["H_eff"]
    num_sites = H_eff.shape[0]
    eigenvalue_index = np.arange(1, num_sites + 1)
    figure, axes = plt.subplots(1, 3, figsize=(12.0, 3.8))

    color_limit = np.max(np.abs(H_eff))
    image = axes[0].imshow(
        H_eff,
        origin="lower",
        cmap="RdBu_r",
        vmin=-color_limit,
        vmax=color_limit,
    )
    axes[0].set_xlabel("Interface site")
    axes[0].set_ylabel("Interface site")
    axes[0].set_title(r"$H_{\mathrm{eff}}$")
    figure.colorbar(image, ax=axes[0], fraction=0.046, pad=0.04)

    axes[1].scatter(
        eigenvalue_index,
        results["eigenvalues_generalized"],
        s=45,
        facecolors="none",
        edgecolors="tab:blue",
        label=r"$K D=\lambda S D$",
    )
    axes[1].scatter(
        eigenvalue_index,
        results["eigenvalues_effective"],
        s=20,
        color="tab:orange",
        marker="x",
        label=r"$H_{\mathrm{eff}}\psi=\lambda\psi$",
    )
    axes[1].axhline(0.0, color="0.6", linewidth=0.8)
    axes[1].set_xlabel("Eigenvalue index")
    axes[1].set_ylabel(r"$\lambda$")
    axes[1].set_title("Generalized--standard spectra")
    axes[1].legend(fontsize=8)

    bond_index = np.arange(1, 2 * num_cells)
    axes[2].plot(
        bond_index,
        perturbation["clean_couplings"],
        marker="o",
        linestyle="--",
        color="0.45",
        label="Clean",
    )
    axes[2].plot(
        bond_index,
        perturbation["perturbed_couplings"],
        marker="s",
        color="tab:red",
        label="One perturbed layer",
    )
    perturbed_external_layer = perturbation["perturbed_external_layer"]
    axes[2].axvline(
        2 * perturbed_external_layer,
        color="tab:blue",
        linewidth=1.0,
        linestyle=":",
        label=rf"perturbed $n_{{2,{perturbed_external_layer}}}$",
    )
    axes[2].set_xticks(bond_index)
    axes[2].set_xticklabels(
        perturbation["bond_labels"], rotation=60, fontsize=7
    )
    axes[2].set_xlabel("Effective bond")
    axes[2].set_ylabel("Coupling")
    axes[2].set_title("Local index change: correlated bonds")
    axes[2].legend(fontsize=8)

    for axis in axes:
        axis.grid(alpha=0.2)
    figure.tight_layout()
    figure.savefig(output_figure, dpi=180)
    plt.close(figure)


def run_regression_checks(results):
    """Fail if any required identity is outside numerical precision."""
    tolerances = {
        "symmetry_error": 1e-13,
        "zero_diagonal_error": 1e-14,
        "long_range_error": 1e-14,
        "coupling_error": 1e-14,
        "chiral_error": 1e-13,
        "pairing_error": 1e-12,
        "eigenvalue_error": 1e-12,
        "generalized_residual": 1e-12,
        "field_reconstruction_error": 1e-11,
    }
    for name, value in results["metrics"].items():
        print(f"{name}: {value:.3e}")
        if value > tolerances[name]:
            raise AssertionError(
                f"{name}={value:.3e} exceeds {tolerances[name]:.1e}."
            )


def main():
    n_1, n_2, tau_1, tau_2 = generate_disordered_layers()
    mapping = sim.build_generalized_problem(n_1, n_2)
    results = sim.solve_and_check_mapping(mapping)
    perturbation = calculate_local_perturbation()

    run_regression_checks(results)
    plot_results(mapping, results, perturbation)

    np.savez(
        output_data,
        random_seed=random_seed,
        t_bar=t_bar,
        n_1=n_1,
        n_2=n_2,
        tau_1=tau_1,
        tau_2=tau_2,
        K=mapping["K"],
        S=mapping["S"],
        H_eff=mapping["H_eff"],
        s_j=mapping["s_j"],
        v=mapping["v"],
        w=mapping["w"],
        eigenvalues_generalized=results["eigenvalues_generalized"],
        eigenvalues_effective=results["eigenvalues_effective"],
        psi_mode=results["psi_mode"],
        D_mode=results["D_mode"],
        local_perturbation_fraction=local_perturbation_fraction,
        n_1_clean=perturbation["n_1_clean"],
        n_2_clean=perturbation["n_2_clean"],
        n_2_perturbed=perturbation["n_2_perturbed"],
        clean_couplings=perturbation["clean_couplings"],
        perturbed_couplings=perturbation["perturbed_couplings"],
    )

    print("All exact disordered-mapping checks passed.")
    print(f"Figure: {output_figure.resolve()}")
    print(f"Data: {output_data.resolve()}")


if __name__ == "__main__":
    main()
