"""Candidate R-W phase diagram using only the Sections 7 and 8 criterion."""

import sys
from pathlib import Path

SIMULATION_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SIMULATION_DIR))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np

import ptc_sim as sim


N_1_0 = 2.0
T_BAR = 1e-15
R_VALUES = np.linspace(1.01, 1.30, 30)
W_VALUES = np.linspace(0.0, 0.95, 96)
NUM_RATIOS = 200
NUM_SAMPLES = 200
BASE_SEED = 20260814

OUTPUT_FIGURE = sim.result_path("uniform_disorder", "uniform_gamma_R_W_phase_diagram.png")
OUTPUT_DATA = sim.result_path("uniform_disorder", "uniform_gamma_R_W_phase_diagram.npz")


def disorder_patterns():
    """Generate fixed disorder patterns shared by the whole R-W grid."""
    num_cells = NUM_RATIOS + 1
    patterns = np.empty((NUM_SAMPLES, num_cells + 1), dtype=float)
    for sample_index in range(NUM_SAMPLES):
        seed = np.random.SeedSequence([BASE_SEED, NUM_RATIOS, sample_index])
        rng = np.random.default_rng(seed)
        patterns[sample_index] = rng.uniform(-1.0, 1.0, num_cells + 1)
    return patterns


def calculate_gamma(R, W, delta):
    """Calculate one finite-sample gamma_N from the Section 7 mapping."""
    num_cells = NUM_RATIOS + 1
    n_1, n_2, _, _ = sim.uniform_external_layers(
        num_cells=num_cells,
        n_1_0=N_1_0,
        n_2_0=N_1_0 * R,
        W=W,
        delta=delta,
        t_bar=T_BAR,
    )
    v, w = sim.effective_couplings(n_1, n_2)
    return sim.gamma_N(v[:-1], w)


def run_scan():
    """Return all single-sample values and their grid statistics."""
    patterns = disorder_patterns()
    gamma_samples = np.empty(
        (R_VALUES.size, W_VALUES.size, NUM_SAMPLES), dtype=float
    )
    for sample_index, delta in enumerate(patterns):
        for R_index, R in enumerate(R_VALUES):
            for W_index, W in enumerate(W_VALUES):
                gamma_samples[R_index, W_index, sample_index] = calculate_gamma(
                    R, W, delta
                )

    if not np.all(np.isfinite(gamma_samples)):
        raise AssertionError("The R-W scan produced a non-finite gamma_N value.")
    gamma_mean = np.mean(gamma_samples, axis=2)
    gamma_std = np.std(gamma_samples, axis=2, ddof=1)
    gamma_sem = gamma_std / np.sqrt(NUM_SAMPLES)
    fraction_negative = np.mean(gamma_samples < 0.0, axis=2)
    return gamma_samples, gamma_mean, gamma_std, gamma_sem, fraction_negative


def boundary_estimates(gamma_mean):
    """Interpolate the first mean-gamma zero crossing for every R value."""
    estimates = np.full(R_VALUES.size, np.nan, dtype=float)
    left_indices = np.full(R_VALUES.size, -1, dtype=int)
    for R_index, values in enumerate(gamma_mean):
        changes = np.flatnonzero(np.signbit(values[1:]) != np.signbit(values[:-1]))
        if changes.size == 0:
            continue
        index = int(changes[0])
        W_left, W_right = W_VALUES[index : index + 2]
        gamma_left, gamma_right = values[index : index + 2]
        estimates[R_index] = W_left - gamma_left * (W_right - W_left) / (
            gamma_right - gamma_left
        )
        left_indices[R_index] = index
    return estimates, left_indices


def plot_phase_diagram(gamma_mean, fraction_negative, estimates):
    """Plot the mean criterion and finite-sample negative fraction."""
    figure, axes = plt.subplots(1, 2, figsize=(11.0, 4.3), sharex=True, sharey=True)
    extent = [W_VALUES[0], W_VALUES[-1], R_VALUES[0], R_VALUES[-1]]

    limit = float(np.max(np.abs(gamma_mean)))
    mean_image = axes[0].imshow(
        gamma_mean,
        origin="lower",
        aspect="auto",
        extent=extent,
        cmap="RdBu_r",
        norm=TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit),
    )
    fraction_image = axes[1].imshow(
        fraction_negative,
        origin="lower",
        aspect="auto",
        extent=extent,
        cmap="viridis",
        vmin=0.0,
        vmax=1.0,
    )

    valid = np.isfinite(estimates)
    for axis in axes:
        axis.plot(
            estimates[valid],
            R_VALUES[valid],
            color="black",
            linewidth=1.6,
            label=r"$\langle\gamma_N\rangle=0$",
        )
        axis.set_xlabel(r"Disorder strength $W$")
        axis.legend(loc="upper left")
    axes[0].set_ylabel(r"Baseline ratio $R=n_{2,0}/n_{1,0}$")
    axes[0].set_title(r"Sample mean $\langle\gamma_N\rangle$")
    axes[1].set_title(r"Fraction with $\gamma_N<0$")
    figure.colorbar(mean_image, ax=axes[0], label=r"$\langle\gamma_N\rangle$")
    figure.colorbar(fraction_image, ax=axes[1], label=r"$P_N(\gamma_N<0)$")
    figure.tight_layout()
    figure.savefig(OUTPUT_FIGURE, dpi=180)
    plt.close(figure)


def print_summary(gamma_mean, gamma_sem, fraction_negative, estimates):
    """Print selected finite-size boundary points and conservative regions."""
    print(
        f"R-W candidate phase diagram: N={NUM_RATIOS}, samples={NUM_SAMPLES}, "
        f"grid={R_VALUES.size}x{W_VALUES.size}"
    )
    print("\nSelected mean-gamma zero-crossing estimates:")
    for target in [1.01, 1.05, 1.10, 1.15, 1.20, 1.25, 1.30]:
        index = int(np.argmin(np.abs(R_VALUES - target)))
        if np.isfinite(estimates[index]):
            print(f"  R={R_VALUES[index]:.2f}: W_0(N)={estimates[index]:.5f}")
        else:
            print(f"  R={R_VALUES[index]:.2f}: no crossing on W <= {W_VALUES[-1]:.2f}")

    conservative = gamma_mean + 1.96 * gamma_sem < 0.0
    print("\nFirst grid point whose mean 95% interval is fully negative:")
    for target in [1.01, 1.05, 1.10, 1.15, 1.20, 1.25, 1.30]:
        R_index = int(np.argmin(np.abs(R_VALUES - target)))
        indices = np.flatnonzero(conservative[R_index])
        if indices.size:
            W_index = int(indices[0])
            print(
                f"  R={R_VALUES[R_index]:.2f}: W={W_VALUES[W_index]:.3f}, "
                f"fraction={fraction_negative[R_index, W_index]:.3f}"
            )
        else:
            print(f"  R={R_VALUES[R_index]:.2f}: none")


def main():
    results = run_scan()
    gamma_samples, gamma_mean, gamma_std, gamma_sem, fraction_negative = results
    estimates, left_indices = boundary_estimates(gamma_mean)
    print_summary(gamma_mean, gamma_sem, fraction_negative, estimates)
    plot_phase_diagram(gamma_mean, fraction_negative, estimates)
    np.savez_compressed(
        OUTPUT_DATA,
        R_values=R_VALUES,
        W_values=W_VALUES,
        num_ratios=NUM_RATIOS,
        num_samples=NUM_SAMPLES,
        base_seed=BASE_SEED,
        n_1_0=N_1_0,
        t_bar=T_BAR,
        gamma_samples=gamma_samples,
        gamma_mean=gamma_mean,
        gamma_std=gamma_std,
        gamma_sem=gamma_sem,
        fraction_negative=fraction_negative,
        boundary_estimates=estimates,
        boundary_left_indices=left_indices,
    )
    print(f"\nFigure: {OUTPUT_FIGURE.resolve()}")
    print(f"Data: {OUTPUT_DATA.resolve()}")


if __name__ == "__main__":
    main()
