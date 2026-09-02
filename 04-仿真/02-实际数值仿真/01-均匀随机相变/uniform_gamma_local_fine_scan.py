"""Local fine scan of the uniform-disorder gamma_N sign change."""

import csv
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/ptc-matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SIMULATION_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SIMULATION_DIR))

import ptc_sim as sim


TASK_DIR = Path(__file__).resolve().parent
CONFIG_PATH = TASK_DIR / "配置" / "uniform_gamma_local_fine_scan.json"
OUTPUT_STEM = "uniform_gamma_local_fine_scan"
OUTPUT_FIGURE = sim.result_path("uniform_disorder", f"{OUTPUT_STEM}.png")
OUTPUT_DATA = sim.result_path("uniform_disorder", f"{OUTPUT_STEM}.npz")
OUTPUT_METADATA = sim.result_path("uniform_disorder", f"{OUTPUT_STEM}.json")
OUTPUT_SUMMARY = sim.result_path("uniform_disorder", f"{OUTPUT_STEM}.csv")


def load_config(path=CONFIG_PATH):
    """Load and validate the read-only scan configuration."""
    path = Path(path)
    with path.open(encoding="utf-8") as stream:
        config = json.load(stream)

    required = {
        "data_format_version",
        "n_1_0",
        "n_2_0",
        "t_bar",
        "W_min",
        "W_max",
        "W_step",
        "num_ratios_values",
        "num_samples",
        "base_seed",
        "num_bootstrap",
        "bootstrap_seed",
    }
    missing = required.difference(config)
    if missing:
        raise ValueError(f"Missing configuration fields: {sorted(missing)}")

    for name in ("n_1_0", "n_2_0", "t_bar", "W_step"):
        if not np.isfinite(config[name]) or config[name] <= 0.0:
            raise ValueError(f"{name} must be positive and finite.")
    if not 0.0 <= config["W_min"] < config["W_max"] < 1.0:
        raise ValueError("The local W range must satisfy 0 <= W_min < W_max < 1.")
    if config["num_samples"] < 2 or config["num_bootstrap"] < 1:
        raise ValueError("The scan needs at least two samples and one bootstrap draw.")

    sizes = np.asarray(config["num_ratios_values"], dtype=int)
    if sizes.ndim != 1 or sizes.size < 2 or np.any(sizes < 1):
        raise ValueError("num_ratios_values must contain at least two positive sizes.")
    if np.any(np.diff(sizes) <= 0):
        raise ValueError("num_ratios_values must be strictly increasing.")

    num_steps = int(round((config["W_max"] - config["W_min"]) / config["W_step"]))
    W_values = config["W_min"] + config["W_step"] * np.arange(num_steps + 1)
    if not np.isclose(W_values[-1], config["W_max"], rtol=0.0, atol=1e-12):
        raise ValueError("W_step must divide the configured local W interval exactly.")
    return config, sizes, W_values


CONFIG, NUM_RATIOS_VALUES, W_VALUES = load_config()
N_1_0 = float(CONFIG["n_1_0"])
N_2_0 = float(CONFIG["n_2_0"])
T_BAR = float(CONFIG["t_bar"])
NUM_SAMPLES = int(CONFIG["num_samples"])
BASE_SEED = int(CONFIG["base_seed"])
NUM_BOOTSTRAP = int(CONFIG["num_bootstrap"])
BOOTSTRAP_SEED = int(CONFIG["bootstrap_seed"])


def sample_delta(num_ratios, sample_index):
    """Generate one reproducible disorder pattern shared by all local W values."""
    num_ratios = int(num_ratios)
    seed = np.random.SeedSequence([BASE_SEED, num_ratios, sample_index])
    rng = np.random.default_rng(seed)
    num_cells = num_ratios + 1
    return rng.uniform(-1.0, 1.0, num_cells + 1)


def sample_curve(num_ratios, delta):
    """Map one fixed disorder pattern and directly calculate gamma_N(W)."""
    num_ratios = int(num_ratios)
    num_cells = num_ratios + 1
    values = np.empty(W_VALUES.size, dtype=float)
    for W_index, W in enumerate(W_VALUES):
        n_1, n_2, tau_1, tau_2 = sim.uniform_external_layers(
            num_cells=num_cells,
            n_1_0=N_1_0,
            n_2_0=N_2_0,
            W=float(W),
            delta=delta,
            t_bar=T_BAR,
        )
        if W_index == 0:
            np.testing.assert_allclose(tau_1 / n_1, T_BAR, rtol=0.0, atol=1e-30)
            np.testing.assert_allclose(tau_2 / n_2, T_BAR, rtol=0.0, atol=1e-30)
        v, w = sim.effective_couplings(n_1, n_2)
        values[W_index] = sim.gamma_N(v[:-1], w)
    return values


def run_scan():
    """Calculate all local curves and finite-size sign statistics."""
    gamma_samples = np.empty(
        (NUM_RATIOS_VALUES.size, W_VALUES.size, NUM_SAMPLES), dtype=float
    )
    for size_index, num_ratios in enumerate(NUM_RATIOS_VALUES):
        for sample_index in range(NUM_SAMPLES):
            delta = sample_delta(num_ratios, sample_index)
            gamma_samples[size_index, :, sample_index] = sample_curve(
                num_ratios, delta
            )
        print(f"Completed N={num_ratios} ({NUM_SAMPLES} samples).", flush=True)

    if not np.all(np.isfinite(gamma_samples)):
        raise AssertionError("The local fine scan produced a non-finite gamma_N value.")

    gamma_mean = np.mean(gamma_samples, axis=2)
    gamma_std = np.std(gamma_samples, axis=2, ddof=1)
    gamma_sem = gamma_std / np.sqrt(NUM_SAMPLES)
    fraction_negative = np.mean(gamma_samples < 0.0, axis=2)
    return gamma_samples, gamma_mean, gamma_std, gamma_sem, fraction_negative


def zero_crossing_estimate(values, W_values=W_VALUES):
    """Interpolate the unique mean-gamma zero crossing on a local grid."""
    values = np.asarray(values, dtype=float)
    W_values = np.asarray(W_values, dtype=float)
    if values.shape != W_values.shape:
        raise ValueError("values and W_values must have identical shapes.")
    changes = np.flatnonzero(np.signbit(values[1:]) != np.signbit(values[:-1]))
    if changes.size != 1:
        return np.nan, -1
    index = int(changes[0])
    W_left, W_right = W_values[index : index + 2]
    gamma_left, gamma_right = values[index : index + 2]
    estimate = W_left - gamma_left * (W_right - W_left) / (
        gamma_right - gamma_left
    )
    return float(estimate), index


def bootstrap_crossing_intervals(gamma_samples):
    """Bootstrap the sample-mean crossing for every finite chain length."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    intervals = np.empty((NUM_RATIOS_VALUES.size, 3), dtype=float)
    valid_counts = np.empty(NUM_RATIOS_VALUES.size, dtype=int)
    for size_index in range(NUM_RATIOS_VALUES.size):
        estimates = np.empty(NUM_BOOTSTRAP, dtype=float)
        for draw in range(NUM_BOOTSTRAP):
            indices = rng.integers(0, NUM_SAMPLES, NUM_SAMPLES)
            bootstrap_mean = np.mean(
                gamma_samples[size_index][:, indices], axis=1
            )
            estimates[draw], _ = zero_crossing_estimate(bootstrap_mean)
        valid = estimates[np.isfinite(estimates)]
        valid_counts[size_index] = valid.size
        if valid.size == 0:
            intervals[size_index] = np.nan
        else:
            intervals[size_index] = np.percentile(valid, [2.5, 50.0, 97.5])
    return intervals, valid_counts


def analyse_scan(gamma_samples, gamma_mean):
    """Locate crossings and verify that the local window brackets each one."""
    crossing_data = [zero_crossing_estimate(values) for values in gamma_mean]
    estimates = np.array([item[0] for item in crossing_data])
    brackets = np.array([item[1] for item in crossing_data], dtype=int)
    if not np.all(np.isfinite(estimates)):
        raise AssertionError(
            "Each tested length must have exactly one mean-gamma crossing in the local range."
        )
    if not np.all(gamma_mean[:, 0] > 0.0) or not np.all(gamma_mean[:, -1] < 0.0):
        raise AssertionError("The configured local W range does not bracket every crossing.")
    intervals, valid_counts = bootstrap_crossing_intervals(gamma_samples)
    if np.any(valid_counts < int(0.99 * NUM_BOOTSTRAP)):
        raise AssertionError("Too many bootstrap curves lack a unique local crossing.")
    return estimates, brackets, intervals, valid_counts


def plot_scan(gamma_mean, gamma_sem, fraction_negative, estimates, intervals):
    """Plot the resolved sign change and negative-sample probability."""
    figure, axes = plt.subplots(1, 2, figsize=(10.6, 4.2))
    colors = plt.cm.viridis(np.linspace(0.12, 0.88, NUM_RATIOS_VALUES.size))

    for size_index, (num_ratios, color) in enumerate(
        zip(NUM_RATIOS_VALUES, colors)
    ):
        mean = gamma_mean[size_index]
        ci95 = 1.96 * gamma_sem[size_index]
        label = rf"$N={num_ratios}$"
        axes[0].plot(W_VALUES, mean, color=color, linewidth=1.8, label=label)
        axes[0].fill_between(
            W_VALUES, mean - ci95, mean + ci95, color=color, alpha=0.14
        )
        axes[0].axvspan(
            intervals[size_index, 0],
            intervals[size_index, 2],
            color=color,
            alpha=0.08,
        )
        axes[0].axvline(estimates[size_index], color=color, linestyle=":", alpha=0.9)
        axes[1].plot(
            W_VALUES,
            fraction_negative[size_index],
            color=color,
            linewidth=1.8,
            label=label,
        )

    axes[0].axhline(0.0, color="black", linewidth=1.0, linestyle="--")
    axes[0].set_xlabel(r"Disorder strength $W$")
    axes[0].set_ylabel(r"Sample mean $\langle\gamma_N\rangle$")
    axes[0].set_title(r"Local fine scan of $\langle\gamma_N\rangle=0$")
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
    figure.savefig(OUTPUT_FIGURE, dpi=200)
    plt.close(figure)


def summary_rows(gamma_mean, gamma_sem, fraction_negative, estimates, brackets, intervals):
    """Build the compact crossing table saved as CSV."""
    rows = []
    for size_index, num_ratios in enumerate(NUM_RATIOS_VALUES):
        bracket = brackets[size_index]
        nearest = int(np.argmin(np.abs(W_VALUES - estimates[size_index])))
        rows.append(
            {
                "N": int(num_ratios),
                "W_bracket_left": float(W_VALUES[bracket]),
                "W_bracket_right": float(W_VALUES[bracket + 1]),
                "W_crossing_interpolated": float(estimates[size_index]),
                "W_crossing_bootstrap_median": float(intervals[size_index, 1]),
                "W_crossing_ci95_lower": float(intervals[size_index, 0]),
                "W_crossing_ci95_upper": float(intervals[size_index, 2]),
                "nearest_W": float(W_VALUES[nearest]),
                "gamma_mean_at_nearest_W": float(gamma_mean[size_index, nearest]),
                "gamma_mean_ci95_half_width": float(1.96 * gamma_sem[size_index, nearest]),
                "fraction_gamma_negative": float(fraction_negative[size_index, nearest]),
            }
        )
    return rows


def save_outputs(results, estimates, brackets, intervals, valid_counts):
    """Save numerical arrays, a readable table, and provenance metadata."""
    gamma_samples, gamma_mean, gamma_std, gamma_sem, fraction_negative = results
    config_bytes = CONFIG_PATH.read_bytes()
    config_hash = hashlib.sha256(config_bytes).hexdigest()
    generated_at = datetime.now(timezone.utc).isoformat()

    np.savez_compressed(
        OUTPUT_DATA,
        data_format_version=int(CONFIG["data_format_version"]),
        generated_at_utc=generated_at,
        config_sha256=config_hash,
        W_values=W_VALUES,
        W_step=float(CONFIG["W_step"]),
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
        bootstrap_crossing_intervals=intervals,
        bootstrap_valid_counts=valid_counts,
    )

    rows = summary_rows(
        gamma_mean, gamma_sem, fraction_negative, estimates, brackets, intervals
    )
    with OUTPUT_SUMMARY.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    metadata = {
        "data_format_version": int(CONFIG["data_format_version"]),
        "generated_at_utc": generated_at,
        "configuration": CONFIG,
        "configuration_file": str(CONFIG_PATH.relative_to(SIMULATION_DIR)),
        "configuration_sha256": config_hash,
        "random_pattern_recipe": "SeedSequence([base_seed, N, sample_index])",
        "random_pattern_reuse": "The same delta sequence is reused for all W at fixed N and sample_index.",
        "gamma_definition": "mean(log(abs(v[:-1] / w))) after the exact Section 7 mapping",
        "outputs": {
            "figure": OUTPUT_FIGURE.name,
            "data": OUTPUT_DATA.name,
            "summary": OUTPUT_SUMMARY.name,
        },
    }
    with OUTPUT_METADATA.open("w", encoding="utf-8") as stream:
        json.dump(metadata, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    return rows


def print_summary(rows, valid_counts):
    """Print finite-size crossing estimates and their sampling uncertainty."""
    print(
        f"Local gamma_N fine scan: W=[{W_VALUES[0]:.4f}, {W_VALUES[-1]:.4f}], "
        f"step={CONFIG['W_step']:.4f}, points={W_VALUES.size}, samples={NUM_SAMPLES}"
    )
    print("\n N    bracket             crossing    bootstrap 95% CI       P(gamma_N<0) nearby")
    for row, valid in zip(rows, valid_counts):
        print(
            f"{row['N']:4d}  [{row['W_bracket_left']:.4f}, {row['W_bracket_right']:.4f}]  "
            f"{row['W_crossing_interpolated']:.6f}   "
            f"[{row['W_crossing_ci95_lower']:.6f}, {row['W_crossing_ci95_upper']:.6f}]  "
            f"{row['fraction_gamma_negative']:.3f} "
            f"({valid}/{NUM_BOOTSTRAP} bootstrap crossings)"
        )


def main():
    results = run_scan()
    gamma_samples, gamma_mean, _, gamma_sem, fraction_negative = results
    estimates, brackets, intervals, valid_counts = analyse_scan(
        gamma_samples, gamma_mean
    )
    plot_scan(gamma_mean, gamma_sem, fraction_negative, estimates, intervals)
    rows = save_outputs(results, estimates, brackets, intervals, valid_counts)
    print_summary(rows, valid_counts)
    print(f"\nFigure: {OUTPUT_FIGURE.resolve()}")
    print(f"Data: {OUTPUT_DATA.resolve()}")
    print(f"Summary: {OUTPUT_SUMMARY.resolve()}")
    print(f"Metadata: {OUTPUT_METADATA.resolve()}")


if __name__ == "__main__":
    main()
