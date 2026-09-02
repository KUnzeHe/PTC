"""Finite-size convergence of seed-resolved gamma_N zero crossings."""

import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/ptc-matplotlib")

SIMULATION_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SIMULATION_DIR))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq

import ptc_sim as sim


N_1_0 = 2.0
R = 1.05
N_2_0 = N_1_0 * R
T_BAR = 1e-15
W_LOWER = 0.0
W_UPPER = 0.999999
NUM_RATIOS_VALUES = np.array(
    [200, 400, 800, 1600, 3200, 6400, 12800, 25600, 51200, 102400], dtype=int
)
NUM_SAMPLES = 500
BASE_SEED = 20260814

OUTPUT_FIGURE = sim.result_path("uniform_disorder", "uniform_gamma_seed_convergence.png")
OUTPUT_DATA = sim.result_path("uniform_disorder", "uniform_gamma_seed_convergence.npz")


def nested_disorder_patterns():
    """Generate one longest disorder sequence per seed for prefix comparisons."""
    max_num_ratios = int(np.max(NUM_RATIOS_VALUES))
    patterns = np.empty((NUM_SAMPLES, max_num_ratios + 2), dtype=float)
    for sample_index in range(NUM_SAMPLES):
        seed = np.random.SeedSequence([BASE_SEED, sample_index])
        rng = np.random.default_rng(seed)
        patterns[sample_index] = rng.uniform(-1.0, 1.0, max_num_ratios + 2)
    return patterns


def gamma_at_W(num_ratios, delta, W):
    """Calculate one seed's gamma_N(W) by the Sections 7 and 8 path."""
    num_ratios = int(num_ratios)
    num_cells = num_ratios + 1
    n_1, n_2, _, _ = sim.uniform_external_layers(
        num_cells=num_cells,
        n_1_0=N_1_0,
        n_2_0=N_2_0,
        W=W,
        delta=delta[: num_cells + 1],
        t_bar=T_BAR,
    )
    v, w = sim.effective_couplings(n_1, n_2)
    return sim.gamma_N(v[:-1], w)


def bounded_zero_crossing(function):
    """Solve one bracketed gamma_N zero and return its numerical residual."""
    gamma_lower = float(function(W_LOWER))
    gamma_upper = float(function(W_UPPER))
    if not np.isfinite(gamma_lower) or not np.isfinite(gamma_upper):
        raise AssertionError("A root-bracketing endpoint is not finite.")
    if gamma_lower == 0.0:
        return W_LOWER, 0.0, gamma_lower, gamma_upper
    if np.signbit(gamma_lower) == np.signbit(gamma_upper):
        return np.nan, np.nan, gamma_lower, gamma_upper
    crossing = brentq(
        function,
        W_LOWER,
        W_UPPER,
        xtol=1e-10,
        rtol=1e-12,
    )
    residual = abs(float(function(crossing)))
    return float(crossing), residual, gamma_lower, gamma_upper


def run_scan():
    """Calculate the seed-resolved roots for every nested system size."""
    patterns = nested_disorder_patterns()
    seed_crossings = np.full(
        (NUM_RATIOS_VALUES.size, NUM_SAMPLES), np.nan, dtype=float
    )
    root_residuals = np.full_like(seed_crossings, np.nan)
    gamma_lower = np.full_like(seed_crossings, np.nan)
    gamma_upper = np.full_like(seed_crossings, np.nan)

    for size_index, num_ratios in enumerate(NUM_RATIOS_VALUES):
        for sample_index, delta in enumerate(patterns):
            function = lambda W: gamma_at_W(num_ratios, delta, W)
            crossing, residual, lower, upper = bounded_zero_crossing(function)
            seed_crossings[size_index, sample_index] = crossing
            root_residuals[size_index, sample_index] = residual
            gamma_lower[size_index, sample_index] = lower
            gamma_upper[size_index, sample_index] = upper
        valid = np.count_nonzero(np.isfinite(seed_crossings[size_index]))
        print(
            f"Completed N={num_ratios} ({valid}/{NUM_SAMPLES} roots).",
            flush=True,
        )

    if not np.all(np.isfinite(seed_crossings)):
        raise AssertionError(
            "At least one seed has no gamma_N zero inside the physical W bracket."
        )
    if np.max(root_residuals) >= 1e-8:
        raise AssertionError("At least one root residual is too large.")
    if not np.all(gamma_lower > 0.0) or not np.all(gamma_upper < 0.0):
        raise AssertionError("The expected positive-to-negative root bracket failed.")

    valid_fraction = np.mean(np.isfinite(seed_crossings), axis=1)
    seed_mean = np.mean(seed_crossings, axis=1)
    seed_std = np.std(seed_crossings, axis=1, ddof=1)
    seed_sem = seed_std / np.sqrt(NUM_SAMPLES)
    seed_ci95 = 1.96 * seed_sem
    return {
        "seed_crossings": seed_crossings,
        "root_residuals": root_residuals,
        "gamma_lower": gamma_lower,
        "gamma_upper": gamma_upper,
        "valid_fraction": valid_fraction,
        "seed_mean": seed_mean,
        "seed_std": seed_std,
        "seed_sem": seed_sem,
        "seed_ci95": seed_ci95,
    }


def plot_results(results):
    """Plot the complete-seed mean crossing approaching a horizontal limit."""
    N = NUM_RATIOS_VALUES.astype(float)
    complete = np.isclose(results["valid_fraction"], 1.0)
    if np.count_nonzero(complete) < 2:
        raise AssertionError("At least two sizes need crossings for every seed.")

    complete_N = N[complete]
    complete_mean = results["seed_mean"][complete]
    complete_ci95 = results["seed_ci95"][complete]
    largest_size_reference = complete_mean[-1]

    figure, axis = plt.subplots(figsize=(7.2, 4.5))
    axis.errorbar(
        complete_N,
        complete_mean,
        #yerr=complete_ci95,
        marker="o",
        linewidth=2.0,
        markersize=7,
        capsize=4,
        label=r"mean $\overline{W_c}(N)$ over 500 seeds",
    )
    '''axis.axhline(
        largest_size_reference,
        color="tab:red",
        linestyle="--",
        linewidth=1.5,
        label=rf"largest-size reference: {largest_size_reference:.4f}",
    )'''
    '''axis.fill_between(
        complete_N,
        complete_mean - complete_ci95,
        complete_mean + complete_ci95,
        alpha=0.12,
        color="tab:blue",
    )'''
    axis.set_xscale("log", base=2)
    tick_values = np.array([200, 800, 3200, 12800, 102400])
    tick_values = tick_values[np.isin(tick_values, complete_N)]
    axis.set_xticks(tick_values, labels=[str(value) for value in tick_values])
    axis.set_xlabel(r"Chain length $N$")
    axis.set_ylabel(r"Mean zero crossing $\overline{W_c}(N)$")
    axis.set_title(r"Finite-size convergence of the mean seed-wise $W_c$")
    axis.grid(alpha=0.25)
    axis.legend(fontsize=9)
    figure.tight_layout()
    figure.savefig(OUTPUT_FIGURE, dpi=180)
    plt.close(figure)


def print_summary(results):
    """Print the statistics needed to assess numerical convergence."""
    print(
        f"Seed convergence: R={R:.2f}, samples={NUM_SAMPLES}, "
        f"root bracket=[{W_LOWER:.1f}, {W_UPPER:.6f}]"
    )
    print(
        "\n N   valid    mean Wc    95% CI(mean)   std(seed)"
    )
    for index, num_ratios in enumerate(NUM_RATIOS_VALUES):
        print(
            f"{num_ratios:3d}  {results['valid_fraction'][index]:.3f}   "
            f"{results['seed_mean'][index]:.6f}   "
            f"+/-{results['seed_ci95'][index]:.6f}      "
            f"{results['seed_std'][index]:.6f}"
        )
    print(
        "\nOnly sizes with valid crossings for all seeds are shown in the "
        "main convergence figure."
    )


def main():
    results = run_scan()
    print_summary(results)
    plot_results(results)
    np.savez_compressed(
        OUTPUT_DATA,
        W_lower=W_LOWER,
        W_upper=W_UPPER,
        num_ratios_values=NUM_RATIOS_VALUES,
        num_samples=NUM_SAMPLES,
        base_seed=BASE_SEED,
        n_1_0=N_1_0,
        n_2_0=N_2_0,
        R=R,
        t_bar=T_BAR,
        **results,
    )
    print(f"\nFigure: {OUTPUT_FIGURE.resolve()}")
    print(f"Data: {OUTPUT_DATA.resolve()}")


if __name__ == "__main__":
    main()
