"""First coarse uniform-disorder scan using only Sections 7 and 8."""

import sys
from pathlib import Path

SIMULATION_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SIMULATION_DIR))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import ptc_sim as sim


N_1_0 = 2.0
N_2_0 = 2.1
T_BAR = 1e-15
W_VALUES = np.linspace(0.0, 1., 21, endpoint=False)
NUM_RATIOS_VALUES = np.array([50, 100, 200], dtype=int)
NUM_SAMPLES = 200
BASE_SEED = 20260814

OUTPUT_FIGURE = sim.result_path("uniform_disorder", "uniform_gamma_coarse_scan.png")
OUTPUT_DATA = sim.result_path("uniform_disorder", "uniform_gamma_coarse_scan.npz")


def sample_delta(num_ratios, sample_index):
    """Generate one reproducible disorder pattern, shared by all W values."""
    num_ratios = int(num_ratios)
    seed = np.random.SeedSequence([BASE_SEED, num_ratios, sample_index])
    rng = np.random.default_rng(seed)
    num_cells = num_ratios + 1
    return rng.uniform(-1.0, 1.0, num_cells + 1)


def calculate_sample_gamma(num_ratios, W, delta):
    """Map one refractive-index sample to couplings and calculate gamma_N."""
    num_ratios = int(num_ratios)
    num_cells = num_ratios + 1
    n_1, n_2, tau_1, tau_2 = sim.uniform_external_layers(
        num_cells=num_cells,
        n_1_0=N_1_0,
        n_2_0=N_2_0,
        W=W,
        delta=delta,
        t_bar=T_BAR,
    )
    np.testing.assert_allclose(tau_1 / n_1, T_BAR, rtol=0.0, atol=1e-30)
    np.testing.assert_allclose(tau_2 / n_2, T_BAR, rtol=0.0, atol=1e-30)

    v, w = sim.effective_couplings(n_1, n_2)
    if v.size != num_ratios + 1 or w.size != num_ratios:
        raise AssertionError("The mapped coupling lengths are inconsistent.")
    return sim.gamma_N(v[:-1], w)


def run_scan():
    """Return all sample values and their basic finite-size statistics."""
    gamma_samples = np.empty(
        (NUM_RATIOS_VALUES.size, W_VALUES.size, NUM_SAMPLES), dtype=float
    )

    for size_index, num_ratios in enumerate(NUM_RATIOS_VALUES):
        for sample_index in range(NUM_SAMPLES):
            delta = sample_delta(num_ratios, sample_index)
            for W_index, W in enumerate(W_VALUES):
                gamma_samples[size_index, W_index, sample_index] = (
                    calculate_sample_gamma(num_ratios, W, delta)
                )

    if not np.all(np.isfinite(gamma_samples)):
        raise AssertionError("The scan produced a non-finite gamma_N value.")
    clean_values = gamma_samples[:, 0, :]
    if np.max(np.std(clean_values, axis=1)) > 1e-14:
        raise AssertionError("W=0 should be independent of the random sample.")
    if np.any(np.mean(clean_values, axis=1) <= 0.0):
        raise AssertionError("The selected clean baseline is not trivial.")

    gamma_mean = np.mean(gamma_samples, axis=2)
    gamma_std = np.std(gamma_samples, axis=2, ddof=1)
    gamma_sem = gamma_std / np.sqrt(NUM_SAMPLES)
    fraction_negative = np.mean(gamma_samples < 0.0, axis=2)
    return gamma_samples, gamma_mean, gamma_std, gamma_sem, fraction_negative


def candidate_segments(gamma_mean):
    """Return coarse W-grid segments whose mean gamma is negative for all sizes."""
    mask = np.all(gamma_mean < 0.0, axis=0)
    indices = np.flatnonzero(mask)
    if indices.size == 0:
        return []
    groups = np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1)
    return [(float(W_VALUES[group[0]]), float(W_VALUES[group[-1]])) for group in groups]


def plot_scan(gamma_mean, gamma_sem, fraction_negative):
    """Plot the mean criterion and the fraction of negative-gamma samples."""
    figure, axes = plt.subplots(1, 2, figsize=(10.2, 4.0))
    colors = plt.cm.viridis(np.linspace(0.15, 0.85, NUM_RATIOS_VALUES.size))

    for size_index, (num_ratios, color) in enumerate(
        zip(NUM_RATIOS_VALUES, colors)
    ):
        mean = gamma_mean[size_index]
        ci95 = 1.96 * gamma_sem[size_index]
        label = rf"Chain length $N={num_ratios}$"
        axes[0].plot(W_VALUES, mean, marker="o", markersize=3, color=color, label=label)
        #axes[0].fill_between(W_VALUES, mean - ci95, mean + ci95, color=color, alpha=0.16)
        axes[1].plot(
            W_VALUES,
            fraction_negative[size_index],
            marker="o",
            markersize=3,
            color=color,
            label=label,
        )

    axes[0].axhline(0.0, color="black", linewidth=1.0, linestyle="--")
    axes[0].set_xlabel(r"Disorder strength $W$")
    axes[0].set_ylabel(r"Sample mean $\langle\gamma_N\rangle$")
    #axes[0].set_title(r"Section 8 criterion")
    axes[1].set_xlabel(r"Disorder strength $W$")
    axes[1].set_ylabel(r"Fraction with $\gamma_N<0$")
    axes[1].set_ylim(-0.02, 1.02)
    #axes[1].set_title(r"Finite-sample sign statistics")

    for axis in axes:
        axis.set_xlim(W_VALUES[0], W_VALUES[-1])
        axis.grid(alpha=0.25)
        axis.legend()
    figure.tight_layout()
    figure.savefig(OUTPUT_FIGURE, dpi=180)
    plt.close(figure)


def print_summary(gamma_mean, gamma_sem, fraction_negative):
    """Print the coarse-grid values near every sign change and candidate segment."""
    print("Clean baseline:")
    for size_index, num_ratios in enumerate(NUM_RATIOS_VALUES):
        print(f"  N={num_ratios:3d}: gamma_N(W=0)={gamma_mean[size_index, 0]:+.8f}")

    print("\nCoarse sign-change brackets:")
    for size_index, num_ratios in enumerate(NUM_RATIOS_VALUES):
        signs = np.signbit(gamma_mean[size_index])
        changes = np.flatnonzero(signs[1:] != signs[:-1])
        if changes.size == 0:
            print(f"  N={num_ratios:3d}: none")
            continue
        for index in changes:
            print(
                f"  N={num_ratios:3d}: W in [{W_VALUES[index]:.2f}, "
                f"{W_VALUES[index + 1]:.2f}]"
            )

    segments = candidate_segments(gamma_mean)
    print("\nCoarse candidate grid segments (mean gamma_N < 0 for every tested N):")
    if segments:
        for start, end in segments:
            print(f"  W in [{start:.2f}, {end:.2f}]")
    else:
        print("  none")

    largest = -1
    print(f"\nLargest size N={NUM_RATIOS_VALUES[largest]} near the first sign change:")
    order = np.argsort(np.abs(gamma_mean[largest]))[:4]
    for index in np.sort(order):
        print(
            f"  W={W_VALUES[index]:.2f}: mean={gamma_mean[largest, index]:+.6f}, "
            f"95% half-width={1.96 * gamma_sem[largest, index]:.6f}, "
            f"fraction(gamma_N<0)={fraction_negative[largest, index]:.3f}"
        )


def main():
    results = run_scan()
    gamma_samples, gamma_mean, gamma_std, gamma_sem, fraction_negative = results
    print_summary(gamma_mean, gamma_sem, fraction_negative)
    plot_scan(gamma_mean, gamma_sem, fraction_negative)
    np.savez_compressed(
        OUTPUT_DATA,
        W_values=W_VALUES,
        num_ratios_values=NUM_RATIOS_VALUES,
        num_samples=NUM_SAMPLES,
        base_seed=BASE_SEED,
        n_1_0=N_1_0,
        n_2_0=N_2_0,
        t_bar=T_BAR,
        gamma_samples=gamma_samples,
        gamma_mean=gamma_mean,
        gamma_std=gamma_std,
        gamma_sem=gamma_sem,
        fraction_negative=fraction_negative,
    )
    print(f"\nFigure: {OUTPUT_FIGURE.resolve()}")
    print(f"Data: {OUTPUT_DATA.resolve()}")


if __name__ == "__main__":
    main()
