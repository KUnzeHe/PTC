"""Minimal Section 9 winding validation on samples from the existing scan."""

import sys
from pathlib import Path

SIMULATION_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SIMULATION_DIR))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import ptc_sim as sim


SOURCE_DATA = sim.result_path("uniform_disorder", "uniform_gamma_fine_scan.npz")
OUTPUT_FIGURE = sim.result_path(
    "theory_validation", "section9_winding_validation.png"
)
OUTPUT_DATA = sim.result_path(
    "theory_validation", "section9_winding_validation.npz"
)

TARGET_W = np.array([0.0, 0.30, 0.52, 0.71])
NUM_SAMPLES = 24
BULK_FRACTIONS = np.array([0.4, 0.5, 0.6])
PRIMARY_BULK_FRACTION = 0.5
CLASSIFICATION_THRESHOLD = 0.5


def centered_mean(values, fraction):
    """Average a one-dimensional marker over a centered window."""
    size = max(1, int(np.floor(fraction * values.size)))
    start = (values.size - size) // 2
    return float(np.mean(values[start : start + size]))


def sample_delta(base_seed, num_ratios, sample_index):
    """Regenerate the exact disorder pattern used by the saved scan."""
    seed = np.random.SeedSequence([base_seed, num_ratios, sample_index])
    rng = np.random.default_rng(seed)
    num_cells = num_ratios + 1
    return rng.uniform(-1.0, 1.0, num_cells + 1)


def edge_weights(v, w):
    """Return left/right weights of the exact A-sublattice zero-mode profile."""
    log_amplitude = np.concatenate(
        ([0.0], np.cumsum(np.log(np.abs(v)) - np.log(np.abs(w))))
    )
    probability = np.exp(2.0 * (log_amplitude - np.max(log_amplitude)))
    probability /= np.sum(probability)
    edge_cells = max(5, v.size // 20)
    return (
        float(np.sum(probability[:edge_cells])),
        float(np.sum(probability[-edge_cells:])),
    )


def clean_limit_validation():
    """Check sign and bulk-window convergence before using disorder."""
    sizes = np.array([60, 120, 240], dtype=int)
    trivial = np.empty((sizes.size, BULK_FRACTIONS.size))
    topological = np.empty_like(trivial)
    for size_index, num_cells in enumerate(sizes):
        for fraction_index, fraction in enumerate(BULK_FRACTIONS):
            trivial[size_index, fraction_index] = sim.finite_winding_number(
                np.full(num_cells, 1.2),
                np.full(num_cells - 1, 0.8),
                bulk_fraction=fraction,
            )
            topological[size_index, fraction_index] = sim.finite_winding_number(
                np.full(num_cells, 0.8),
                np.full(num_cells - 1, 1.2),
                bulk_fraction=fraction,
            )
    if np.max(np.abs(trivial[-1])) > 1e-5:
        raise AssertionError("The clean trivial winding did not converge to zero.")
    if np.max(np.abs(topological[-1] - 1.0)) > 1e-5:
        raise AssertionError("The clean topological winding did not converge to one.")
    return sizes, trivial, topological


def run_validation():
    """Evaluate winding, gamma and edge localization on saved-scan samples."""
    if not SOURCE_DATA.exists():
        raise FileNotFoundError(f"Missing source scan: {SOURCE_DATA}")

    with np.load(SOURCE_DATA) as source:
        W_grid = source["W_values"]
        num_ratios_values = source["num_ratios_values"].astype(int)
        source_gamma = source["gamma_samples"]
        base_seed = int(source["base_seed"])
        n_1_0 = float(source["n_1_0"])
        n_2_0 = float(source["n_2_0"])
        t_bar = float(source["t_bar"])
        available_samples = int(source["num_samples"])

        W_indices = np.array(
            [int(np.argmin(np.abs(W_grid - value))) for value in TARGET_W],
            dtype=int,
        )
        if np.unique(W_indices).size != W_indices.size:
            raise AssertionError("Target W values map to duplicate saved grid points.")
        W_values = W_grid[W_indices]
        num_samples = min(NUM_SAMPLES, available_samples)

        shape = (num_ratios_values.size, W_values.size, num_samples)
        winding_samples = np.empty(shape)
        gamma_samples = np.empty(shape)
        left_edge_weight = np.empty(shape)
        right_edge_weight = np.empty(shape)
        window_estimates = np.empty(shape + (BULK_FRACTIONS.size,))
        max_gamma_reconstruction_error = 0.0

        for size_index, num_ratios in enumerate(num_ratios_values):
            num_cells = int(num_ratios) + 1
            for sample_index in range(num_samples):
                delta = sample_delta(base_seed, int(num_ratios), sample_index)
                for selected_index, (W_index, W) in enumerate(
                    zip(W_indices, W_values)
                ):
                    n_1, n_2, _, _ = sim.uniform_external_layers(
                        num_cells,
                        n_1_0,
                        n_2_0,
                        float(W),
                        delta,
                        t_bar,
                    )
                    v, w = sim.effective_couplings(n_1, n_2)
                    gamma = sim.gamma_N(v[:-1], w)
                    expected_gamma = source_gamma[
                        size_index, W_index, sample_index
                    ]
                    max_gamma_reconstruction_error = max(
                        max_gamma_reconstruction_error,
                        abs(gamma - expected_gamma),
                    )

                    winding, local_marker = sim.finite_winding_number(
                        v,
                        w,
                        bulk_fraction=PRIMARY_BULK_FRACTION,
                        return_local_marker=True,
                    )
                    winding_samples[size_index, selected_index, sample_index] = (
                        winding
                    )
                    gamma_samples[size_index, selected_index, sample_index] = gamma
                    for fraction_index, fraction in enumerate(BULK_FRACTIONS):
                        window_estimates[
                            size_index,
                            selected_index,
                            sample_index,
                            fraction_index,
                        ] = centered_mean(local_marker, fraction)
                    left, right = edge_weights(v[:-1], w)
                    left_edge_weight[
                        size_index, selected_index, sample_index
                    ] = left
                    right_edge_weight[
                        size_index, selected_index, sample_index
                    ] = right

    if max_gamma_reconstruction_error > 1e-12:
        raise AssertionError("Regenerated samples do not match the saved scan.")

    winding_mean = np.mean(winding_samples, axis=2)
    winding_sem = np.std(winding_samples, axis=2, ddof=1) / np.sqrt(num_samples)
    fraction_winding_topological = np.mean(
        winding_samples >= CLASSIFICATION_THRESHOLD,
        axis=2,
    )
    fraction_gamma_negative = np.mean(gamma_samples < 0.0, axis=2)
    fraction_left_localized = np.mean(
        left_edge_weight > right_edge_weight,
        axis=2,
    )
    classification_agreement = np.mean(
        (winding_samples >= CLASSIFICATION_THRESHOLD)
        == (gamma_samples < 0.0),
        axis=2,
    )
    window_spread = np.max(window_estimates, axis=3) - np.min(
        window_estimates, axis=3
    )
    return {
        "W_values": W_values,
        "num_ratios_values": num_ratios_values,
        "num_samples": num_samples,
        "base_seed": base_seed,
        "n_1_0": n_1_0,
        "n_2_0": n_2_0,
        "t_bar": t_bar,
        "winding_samples": winding_samples,
        "winding_mean": winding_mean,
        "winding_sem": winding_sem,
        "gamma_samples": gamma_samples,
        "left_edge_weight": left_edge_weight,
        "right_edge_weight": right_edge_weight,
        "fraction_winding_topological": fraction_winding_topological,
        "fraction_gamma_negative": fraction_gamma_negative,
        "fraction_left_localized": fraction_left_localized,
        "classification_agreement": classification_agreement,
        "window_estimates": window_estimates,
        "window_spread": window_spread,
        "max_gamma_reconstruction_error": max_gamma_reconstruction_error,
    }


def plot_results(results):
    """Save one compact comparison figure."""
    W_values = results["W_values"]
    sizes = results["num_ratios_values"]
    figure, axes = plt.subplots(1, 2, figsize=(10.0, 4.0))
    colors = plt.cm.viridis(np.linspace(0.15, 0.85, sizes.size))
    for size_index, (size, color) in enumerate(zip(sizes, colors)):
        mean = results["winding_mean"][size_index]
        error = 1.96 * results["winding_sem"][size_index]
        axes[0].errorbar(
            W_values,
            mean,
            yerr=error,
            marker="o",
            capsize=3,
            color=color,
            label=rf"$N={size}$",
        )
    axes[0].axhline(0.0, color="black", linestyle="--", linewidth=0.8)
    axes[0].axhline(1.0, color="black", linestyle="--", linewidth=0.8)
    axes[0].set_xlabel(r"Disorder strength $W$")
    axes[0].set_ylabel(r"Finite winding $\widehat{\nu}_{\mathrm{PTC}}^{(N)}$")
    axes[0].legend()

    largest = -1
    axes[1].plot(
        W_values,
        results["fraction_winding_topological"][largest],
        marker="o",
        label=r"$\widehat{\nu}^{(N)}\geq0.5$",
    )
    axes[1].plot(
        W_values,
        results["fraction_gamma_negative"][largest],
        marker="s",
        label=r"$\gamma_N<0$",
    )
    axes[1].plot(
        W_values,
        results["fraction_left_localized"][largest],
        marker="^",
        label="left-edge zero mode",
    )
    axes[1].set_xlabel(r"Disorder strength $W$")
    axes[1].set_ylabel(rf"Sample fraction ($N={sizes[largest]}$)")
    axes[1].set_ylim(-0.03, 1.03)
    axes[1].legend()
    for axis in axes:
        axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(OUTPUT_FIGURE, dpi=180)
    plt.close(figure)


def print_summary(clean_sizes, clean_trivial, clean_topological, results):
    """Print the small set of acceptance numbers."""
    print("Clean-limit winding validation:")
    for index, size in enumerate(clean_sizes):
        print(
            f"  N={size:3d}: trivial={clean_trivial[index, 1]:+.6f}, "
            f"topological={clean_topological[index, 1]:+.6f}"
        )
    print(
        "\nRegenerated-sample gamma error: "
        f"{results['max_gamma_reconstruction_error']:.3e}"
    )
    print("\nSame-sample winding / gamma / edge comparison:")
    for size_index, size in enumerate(results["num_ratios_values"]):
        for W_index, W in enumerate(results["W_values"]):
            print(
                f"  N={size:3d}, W={W:.6f}: "
                f"winding={results['winding_mean'][size_index, W_index]:+.3f}, "
                f"fraction(nu>=0.5)="
                f"{results['fraction_winding_topological'][size_index, W_index]:.3f}, "
                f"fraction(gamma<0)="
                f"{results['fraction_gamma_negative'][size_index, W_index]:.3f}, "
                f"fraction(left edge)="
                f"{results['fraction_left_localized'][size_index, W_index]:.3f}"
            )


def main():
    clean_sizes, clean_trivial, clean_topological = clean_limit_validation()
    results = run_validation()
    print_summary(clean_sizes, clean_trivial, clean_topological, results)
    plot_results(results)
    np.savez_compressed(
        OUTPUT_DATA,
        source_data=str(SOURCE_DATA),
        clean_sizes=clean_sizes,
        clean_trivial=clean_trivial,
        clean_topological=clean_topological,
        bulk_fractions=BULK_FRACTIONS,
        primary_bulk_fraction=PRIMARY_BULK_FRACTION,
        classification_threshold=CLASSIFICATION_THRESHOLD,
        **results,
    )
    print(f"\nFigure: {OUTPUT_FIGURE.resolve()}")
    print(f"Data: {OUTPUT_DATA.resolve()}")


if __name__ == "__main__":
    main()
