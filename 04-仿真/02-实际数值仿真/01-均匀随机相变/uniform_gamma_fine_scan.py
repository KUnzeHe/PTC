"""Fine uniform-disorder scan near the Section 8 sign change."""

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
W_VALUES = np.linspace(0., 1., 21, endpoint=False)
NUM_RATIOS_VALUES = np.array([100, 200, 400], dtype=int)
NUM_SAMPLES = 500
BASE_SEED = 20260814
NUM_BOOTSTRAP = 2000
BOOTSTRAP_SEED = 2026081401

OUTPUT_FIGURE = sim.result_path("uniform_disorder", "uniform_gamma_fine_scan.png")
OUTPUT_DATA = sim.result_path("uniform_disorder", "uniform_gamma_fine_scan.npz")


def sample_delta(num_ratios, sample_index):
    """Return a reproducible disorder pattern shared by all W values."""
    num_ratios = int(num_ratios)
    seed = np.random.SeedSequence([BASE_SEED, num_ratios, sample_index])
    rng = np.random.default_rng(seed)
    num_cells = num_ratios + 1
    return rng.uniform(-1.0, 1.0, num_cells + 1)


def sample_curve(num_ratios, delta):
    """Calculate gamma_N(W) for one fixed disorder pattern."""
    num_ratios = int(num_ratios)
    num_cells = num_ratios + 1
    values = np.empty(W_VALUES.size, dtype=float)
    for W_index, W in enumerate(W_VALUES):
        n_1, n_2, _, _ = sim.uniform_external_layers(
            num_cells=num_cells,
            n_1_0=N_1_0,
            n_2_0=N_2_0,
            W=W,
            delta=delta,
            t_bar=T_BAR,
        )
        v, w = sim.effective_couplings(n_1, n_2)
        values[W_index] = sim.gamma_N(v[:-1], w)
    return values


def run_scan():
    """Calculate all samples and finite-size sign statistics."""
    gamma_samples = np.empty(
        (NUM_RATIOS_VALUES.size, W_VALUES.size, NUM_SAMPLES), dtype=float
    )
    for size_index, num_ratios in enumerate(NUM_RATIOS_VALUES):
        for sample_index in range(NUM_SAMPLES):
            delta = sample_delta(num_ratios, sample_index)
            gamma_samples[size_index, :, sample_index] = sample_curve(
                num_ratios, delta
            )

    if not np.all(np.isfinite(gamma_samples)):
        raise AssertionError("The fine scan produced a non-finite gamma_N value.")

    gamma_mean = np.mean(gamma_samples, axis=2)
    gamma_std = np.std(gamma_samples, axis=2, ddof=1)
    gamma_sem = gamma_std / np.sqrt(NUM_SAMPLES)
    fraction_negative = np.mean(gamma_samples < 0.0, axis=2)
    return gamma_samples, gamma_mean, gamma_std, gamma_sem, fraction_negative


def zero_crossing_estimate(values):
    """Linearly interpolate the first mean-gamma sign change on the fine grid."""
    changes = np.flatnonzero(np.signbit(values[1:]) != np.signbit(values[:-1]))
    if changes.size == 0:
        return np.nan, -1
    index = int(changes[0])
    W_left, W_right = W_VALUES[index : index + 2]
    gamma_left, gamma_right = values[index : index + 2]
    estimate = W_left - gamma_left * (W_right - W_left) / (
        gamma_right - gamma_left
    )
    return float(estimate), index


def bootstrap_crossing_intervals(gamma_samples):
    """Estimate sampling uncertainty of each mean-gamma zero crossing."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    intervals = np.empty((NUM_RATIOS_VALUES.size, 3), dtype=float)
    valid_counts = np.empty(NUM_RATIOS_VALUES.size, dtype=int)
    for size_index in range(NUM_RATIOS_VALUES.size):
        estimates = []
        for _ in range(NUM_BOOTSTRAP):
            indices = rng.integers(0, NUM_SAMPLES, NUM_SAMPLES)
            bootstrap_mean = np.mean(
                gamma_samples[size_index][:, indices], axis=1
            )
            estimate, _ = zero_crossing_estimate(bootstrap_mean)
            if np.isfinite(estimate):
                estimates.append(estimate)
        estimates = np.asarray(estimates, dtype=float)
        valid_counts[size_index] = estimates.size
        intervals[size_index] = np.percentile(estimates, [2.5, 50.0, 97.5])
    return intervals, valid_counts


def plot_scan(gamma_mean, gamma_sem, fraction_negative, crossing_estimates):
    """Plot the fine-grid mean and sign fraction for all tested lengths."""
    figure, axes = plt.subplots(1, 2, figsize=(10.4, 4.0))
    colors = plt.cm.viridis(np.linspace(0.15, 0.85, NUM_RATIOS_VALUES.size))

    for size_index, (num_ratios, color) in enumerate(
        zip(NUM_RATIOS_VALUES, colors)
    ):
        mean = gamma_mean[size_index]
        ci95 = 1.96 * gamma_sem[size_index]
        label = rf"Chain length $N={num_ratios}$"
        axes[0].plot(W_VALUES, mean, color=color, label=label)
        axes[0].fill_between(
            W_VALUES, mean - ci95, mean + ci95, color=color, alpha=0.16
        )
        axes[0].axvline(
            crossing_estimates[size_index], color=color, linestyle=":", alpha=0.8
        )
        axes[1].plot(
            W_VALUES,
            fraction_negative[size_index],
            color=color,
            label=label,
        )

    axes[0].axhline(0.0, color="black", linewidth=1.0, linestyle="--")
    axes[0].set_xlabel(r"Disorder strength $W$")
    axes[0].set_ylabel(r"Sample mean $\langle\gamma_N\rangle$")
    axes[0].set_title("Fine scan of the sign change")
    axes[1].axhline(0.5, color="black", linewidth=1.0, linestyle="--")
    axes[1].set_xlabel(r"Disorder strength $W$")
    axes[1].set_ylabel(r"Fraction with $\gamma_N<0$")
    axes[1].set_ylim(-0.02, 1.02)
    axes[1].set_title("Finite-sample sign statistics")

    for axis in axes:
        axis.set_xlim(W_VALUES[0], W_VALUES[-1])
        axis.grid(alpha=0.25)
        axis.legend()
    figure.tight_layout()
    figure.savefig(OUTPUT_FIGURE, dpi=180)
    plt.close(figure)


def print_summary(
    gamma_mean,
    gamma_sem,
    fraction_negative,
    estimates,
    brackets,
    bootstrap_intervals,
    bootstrap_valid_counts,
):
    """Print each finite-size crossing and nearby statistics."""
    print("Fine-grid finite-size sign changes:")
    for size_index, num_ratios in enumerate(NUM_RATIOS_VALUES):
        index = brackets[size_index]
        if index < 0:
            print(f"  N={num_ratios}: no sign change")
            continue
        print(
            f"  N={num_ratios}: bracket=[{W_VALUES[index]:.5f}, "
            f"{W_VALUES[index + 1]:.5f}], interpolated estimate={estimates[size_index]:.6f}"
        )
        lower, median, upper = bootstrap_intervals[size_index]
        print(
            f"         bootstrap 95% interval=[{lower:.6f}, {upper:.6f}], "
            f"median={median:.6f}, valid={bootstrap_valid_counts[size_index]}/{NUM_BOOTSTRAP}"
        )

    print("\nStatistics at the closest grid point to each estimate:")
    for size_index, num_ratios in enumerate(NUM_RATIOS_VALUES):
        nearest = int(np.argmin(np.abs(W_VALUES - estimates[size_index])))
        print(
            f"  N={num_ratios}, W={W_VALUES[nearest]:.5f}: "
            f"mean={gamma_mean[size_index, nearest]:+.7f}, "
            f"95% half-width={1.96 * gamma_sem[size_index, nearest]:.7f}, "
            f"fraction(gamma_N<0)={fraction_negative[size_index, nearest]:.3f}"
        )


def main():
    results = run_scan()
    gamma_samples, gamma_mean, gamma_std, gamma_sem, fraction_negative = results
    crossing_data = [zero_crossing_estimate(values) for values in gamma_mean]
    estimates = np.array([item[0] for item in crossing_data])
    brackets = np.array([item[1] for item in crossing_data], dtype=int)
    if not np.all(np.isfinite(estimates)):
        raise AssertionError("At least one tested length has no sign change in the fine range.")
    bootstrap_intervals, bootstrap_valid_counts = bootstrap_crossing_intervals(
        gamma_samples
    )

    print_summary(
        gamma_mean,
        gamma_sem,
        fraction_negative,
        estimates,
        brackets,
        bootstrap_intervals,
        bootstrap_valid_counts,
    )
    plot_scan(gamma_mean, gamma_sem, fraction_negative, estimates)
    np.savez_compressed(
        OUTPUT_DATA,
        W_values=W_VALUES,
        num_ratios_values=NUM_RATIOS_VALUES,
        num_samples=NUM_SAMPLES,
        base_seed=BASE_SEED,
        num_bootstrap=NUM_BOOTSTRAP,
        bootstrap_seed=BOOTSTRAP_SEED,
        n_1_0=N_1_0,
        n_2_0=N_2_0,
        t_bar=T_BAR,
        gamma_samples=gamma_samples,
        gamma_mean=gamma_mean,
        gamma_std=gamma_std,
        gamma_sem=gamma_sem,
        fraction_negative=fraction_negative,
        crossing_estimates=estimates,
        crossing_left_indices=brackets,
        bootstrap_crossing_intervals=bootstrap_intervals,
        bootstrap_valid_counts=bootstrap_valid_counts,
    )
    print(f"\nFigure: {OUTPUT_FIGURE.resolve()}")
    print(f"Data: {OUTPUT_DATA.resolve()}")


if __name__ == "__main__":
    main()
