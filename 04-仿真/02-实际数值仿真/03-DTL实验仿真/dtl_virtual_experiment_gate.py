"""Joint-tolerance, control, and frequency-window virtual DTL experiment."""

import json
import sys
from pathlib import Path

SIMULATION_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SIMULATION_DIR))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import ptc_sim as sim


PREFERRED_W = 0.32
PREFERRED_RIGHT_RATIO = 1.01
PREFERRED_LEFT_RATIO = 1.08
PREFERRED_LEFT_CELLS = 48
PREFERRED_RIGHT_CELLS = 96
PREFERRED_SEED = 47
STRICT_RIGHT_SLOPE = -0.08
SUBCRITICAL_W = 0.10


def preferred_scale(modulation_frequency):
    """Return the preferred four-state scale at a modulation frequency."""
    n_high = np.sqrt(300.0)
    n_2_mean = n_high / (1.0 + PREFERRED_W)
    n_1 = n_2_mean / PREFERRED_RIGHT_RATIO
    n_2_left = PREFERRED_LEFT_RATIO * n_1
    t_bar = 1.0 / (modulation_frequency * (n_1 + n_2_mean))
    return {
        "n_high": n_high,
        "n_low": n_2_mean * (1.0 - PREFERRED_W),
        "n_2_mean": n_2_mean,
        "n_1": n_1,
        "n_2_left": n_2_left,
        "t_bar": t_bar,
    }


def simulate_virtual_case(
    modulation_frequency,
    disorder_strength,
    disorder_seed,
    realization_seed,
    rise_time,
    index_error_sigma,
    optical_time_error_sigma,
    amplitude_loss_per_period,
    left_cells=PREFERRED_LEFT_CELLS,
    right_cells=PREFERRED_RIGHT_CELLS,
    balanced_pattern=False,
    samples_per_plateau=12,
):
    """Run one finite-edge realization with joint state-level errors."""
    scale = preferred_scale(modulation_frequency)
    layers = sim.build_binary_interface_layers(
        left_cells=left_cells,
        right_cells=right_cells,
        n_1=scale["n_1"],
        n_2_left=scale["n_2_left"],
        n_2_right_mean=scale["n_2_mean"],
        disorder_strength=disorder_strength,
        t_bar=scale["t_bar"],
        random_seed=disorder_seed,
        balanced_pattern=balanced_pattern,
    )
    nominal_n = layers["n_layers"]
    durations = sim.phase_compensated_durations(
        nominal_n, scale["t_bar"], rise_time
    )

    levels = np.unique(np.round(nominal_n, decimals=12))
    level_labels = np.argmin(
        np.abs(nominal_n[:, None] - levels[None, :]), axis=1
    )
    rng = np.random.default_rng(realization_seed)
    index_errors = index_error_sigma * rng.normal(size=levels.size)
    optical_time_errors = optical_time_error_sigma * rng.normal(
        size=levels.size
    )
    actual_n = nominal_n * (1.0 + index_errors[level_labels])
    durations = durations * (1.0 + optical_time_errors[level_labels])

    sampled = sim.sample_compact_raised_cosine_waveform(
        actual_n,
        durations,
        rise_time,
        samples_per_rise=16,
        samples_per_plateau=samples_per_plateau,
    )
    k_0 = np.pi / (2.0 * sim.C_0 * scale["t_bar"])
    reference_period = 1.0 / modulation_frequency
    states = sim.propagate_sampled_waveform(
        k_0,
        sampled["n_segments"],
        sampled["dt_segments"],
        amplitude_loss_per_period=amplitude_loss_per_period,
        reference_period=reference_period,
    )
    energy = sim.normalized_waveform_energy(states, sampled["n_segments"])
    interface_time = float(np.sum(durations[: 2 * left_cells]))
    early = sim.causal_interface_metrics(
        sampled["time_edges"],
        energy,
        interface_time,
        reference_period,
        fit_periods=8.0,
    )
    sustained = sim.causal_interface_metrics(
        sampled["time_edges"],
        energy,
        interface_time,
        reference_period,
        fit_periods=18.0,
    )
    right_log_ratio = float(
        np.mean(np.log(layers["n_2"][left_cells:] / scale["n_1"]))
    )
    return {
        "early": early,
        "sustained": sustained,
        "sample_log_ratio": right_log_ratio,
        "interface_time": interface_time,
        "reference_period": reference_period,
        "duration": float(sampled["time_edges"][-1]),
    }


def strict_discrimination_pass(run):
    """Require both a topological sample sign and a high-contrast causal decay."""
    return bool(
        run["sample_log_ratio"] < 0.0
        and sim.causal_readout_pass(
            run["early"], maximum_right_slope=STRICT_RIGHT_SLOPE
        )
    )


def joint_seed_scan(num_seeds=64, num_realizations=6):
    """Compare target and negative controls under the same joint error budget."""
    disorder_values = np.array([0.0, SUBCRITICAL_W, PREFERRED_W])
    shape = (disorder_values.size, num_seeds, num_realizations)
    passes = np.zeros(shape, dtype=bool)
    right_slopes = np.empty(shape, dtype=float)
    sample_log_ratios = np.empty((disorder_values.size, num_seeds), dtype=float)

    for disorder_index, disorder_strength in enumerate(disorder_values):
        for disorder_seed in range(num_seeds):
            for realization in range(num_realizations):
                realization_seed = (
                    2_000_000
                    + 10_000 * disorder_index
                    + 100 * disorder_seed
                    + realization
                )
                run = simulate_virtual_case(
                    modulation_frequency=130e6,
                    disorder_strength=disorder_strength,
                    disorder_seed=disorder_seed,
                    realization_seed=realization_seed,
                    rise_time=0.25e-9,
                    index_error_sigma=0.0002,
                    optical_time_error_sigma=0.0002,
                    amplitude_loss_per_period=0.02,
                )
                passes[disorder_index, disorder_seed, realization] = (
                    strict_discrimination_pass(run)
                )
                right_slopes[disorder_index, disorder_seed, realization] = (
                    run["early"]["right_amplitude_slope_per_period"]
                )
                sample_log_ratios[disorder_index, disorder_seed] = run[
                    "sample_log_ratio"
                ]

    per_seed_pass_fraction = np.mean(passes, axis=2)
    robust = per_seed_pass_fraction >= 0.8
    target_index = disorder_values.size - 1
    ranking = sorted(
        range(num_seeds),
        key=lambda seed: (
            per_seed_pass_fraction[target_index, seed],
            -np.median(right_slopes[target_index, seed]),
        ),
        reverse=True,
    )
    recommended_seeds = [
        seed for seed in ranking if robust[target_index, seed]
    ][:5]
    return {
        "disorder_values": disorder_values,
        "passes": passes,
        "right_slopes": right_slopes,
        "sample_log_ratios": sample_log_ratios,
        "per_seed_pass_fraction": per_seed_pass_fraction,
        "robust": robust,
        "recommended_iid_seeds": recommended_seeds,
    }


def interface_shift_scan(disorder_seed):
    """Verify that the absolute causal peak follows a moved interface."""
    left_cells = np.array([40, 48, 56])
    programmed_periods = np.empty(left_cells.size, dtype=float)
    peak_periods = np.empty(left_cells.size, dtype=float)
    peak_offsets = np.empty(left_cells.size, dtype=float)
    for index, cells in enumerate(left_cells):
        run = simulate_virtual_case(
            modulation_frequency=130e6,
            disorder_strength=PREFERRED_W,
            disorder_seed=disorder_seed,
            realization_seed=3_000_000 + int(cells),
            rise_time=0.25e-9,
            index_error_sigma=0.0002,
            optical_time_error_sigma=0.0002,
            amplitude_loss_per_period=0.02,
            left_cells=int(cells),
            right_cells=PREFERRED_RIGHT_CELLS,
            balanced_pattern=False,
        )
        programmed_periods[index] = (
            run["interface_time"] / run["reference_period"]
        )
        peak_offsets[index] = run["early"]["peak_offset_periods"]
        peak_periods[index] = programmed_periods[index] + peak_offsets[index]
    fit = np.polyfit(programmed_periods, peak_periods, 1)
    residual = peak_periods - np.polyval(fit, programmed_periods)
    return {
        "left_cells": left_cells,
        "programmed_periods": programmed_periods,
        "peak_periods": peak_periods,
        "peak_offsets": peak_offsets,
        "fit_slope": float(fit[0]),
        "maximum_fit_residual_periods": float(np.max(np.abs(residual))),
    }


def frequency_edge_scan(disorder_seed):
    """Map timing-only edge feasibility against waveform duration.

    The conditioned-balanced readout seed is used deliberately so this scan
    isolates hardware timing instead of finite-sample i.i.d. fluctuations.
    """
    frequencies = np.arange(50e6, 130.0001e6, 2.5e6)
    rise_times = np.array([0.25e-9, 0.35e-9, 0.50e-9])
    slopes = np.empty((rise_times.size, frequencies.size), dtype=float)
    durations = np.empty_like(slopes)
    basic_pass = np.zeros_like(slopes, dtype=bool)
    for rise_index, rise_time in enumerate(rise_times):
        for frequency_index, frequency in enumerate(frequencies):
            run = simulate_virtual_case(
                modulation_frequency=float(frequency),
                disorder_strength=PREFERRED_W,
                disorder_seed=disorder_seed,
                realization_seed=4_000_000,
                rise_time=float(rise_time),
                index_error_sigma=0.0,
                optical_time_error_sigma=0.0,
                amplitude_loss_per_period=0.0,
                balanced_pattern=True,
            )
            slopes[rise_index, frequency_index] = run["sustained"][
                "right_amplitude_slope_per_period"
            ]
            durations[rise_index, frequency_index] = run["duration"]
            basic_pass[rise_index, frequency_index] = bool(
                run["sustained"]["left_amplitude_slope_per_period"] >= 0.02
                and run["sustained"]["right_amplitude_slope_per_period"]
                <= -0.02
            )
    maximum_frequency = []
    feasible_bands_with_two_microseconds = []
    for rise_index in range(rise_times.size):
        passing = frequencies[basic_pass[rise_index]]
        maximum_frequency.append(
            float(np.max(passing)) if passing.size else float("nan")
        )
        feasible_mask = basic_pass[rise_index] & (
            durations[rise_index] <= 2.0e-6
        )
        indices = np.flatnonzero(feasible_mask)
        bands = []
        if indices.size:
            split_points = np.flatnonzero(np.diff(indices) > 1) + 1
            for group in np.split(indices, split_points):
                bands.append(
                    [
                        float(frequencies[group[0]]),
                        float(frequencies[group[-1]]),
                    ]
                )
        feasible_bands_with_two_microseconds.append(bands)
    return {
        "frequencies": frequencies,
        "rise_times": rise_times,
        "slopes": slopes,
        "durations": durations,
        "basic_pass": basic_pass,
        "maximum_frequency": maximum_frequency,
        "feasible_bands_with_two_microseconds": (
            feasible_bands_with_two_microseconds
        ),
    }


def main():
    seed_scan = joint_seed_scan()
    recommended = seed_scan["recommended_iid_seeds"]
    shift_seed = recommended[0] if recommended else PREFERRED_SEED
    shift_scan = interface_shift_scan(shift_seed)
    frequency_scan = frequency_edge_scan(PREFERRED_SEED)

    figure, axes = plt.subplots(2, 3, figsize=(16.0, 9.4))
    ax_slopes, ax_seeds, ax_shift, ax_frequency, ax_window, ax_summary = axes.ravel()

    labels = ["clean W=0", f"subcritical W={SUBCRITICAL_W:.2f}", "target W=0.32"]
    colors = ["tab:gray", "tab:orange", "tab:blue"]
    slope_data = [
        seed_scan["right_slopes"][index].ravel()
        for index in range(len(labels))
    ]
    box = ax_slopes.boxplot(slope_data, tick_labels=labels, patch_artist=True)
    for patch, color in zip(box["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.35)
    ax_slopes.axhline(STRICT_RIGHT_SLOPE, color="tab:red", linestyle="--")
    ax_slopes.set(
        ylabel="early post-interface amplitude slope / period",
        title="A  Joint-tolerance control separation",
    )
    ax_slopes.grid(alpha=0.25, axis="y")

    target = 2
    ax_seeds.scatter(
        seed_scan["sample_log_ratios"][target],
        seed_scan["per_seed_pass_fraction"][target],
        c=np.where(seed_scan["robust"][target], "tab:green", "tab:blue"),
        s=28,
    )
    ax_seeds.axvline(0.0, color="black", linewidth=0.8)
    ax_seeds.axhline(0.8, color="tab:red", linestyle="--")
    for seed in recommended:
        ax_seeds.annotate(
            str(seed),
            (
                seed_scan["sample_log_ratios"][target, seed],
                seed_scan["per_seed_pass_fraction"][target, seed],
            ),
            fontsize=7,
        )
    ax_seeds.set(
        xlabel="finite-sample right log-ratio",
        ylabel="joint-error pass fraction per seed",
        ylim=(-0.03, 1.05),
        title="B  True i.i.d. seed pre-registration",
    )
    ax_seeds.grid(alpha=0.25)

    ax_shift.plot(
        shift_scan["programmed_periods"],
        shift_scan["peak_periods"],
        "o-",
        label="observed causal peak",
    )
    reference_offset = np.mean(shift_scan["peak_offsets"])
    ax_shift.plot(
        shift_scan["programmed_periods"],
        shift_scan["programmed_periods"] + reference_offset,
        "--",
        color="0.4",
        label="unit-slope tracking",
    )
    ax_shift.set(
        xlabel="programmed interface time (periods from start)",
        ylabel="causal peak time (periods from start)",
        title="C  Interface-shift control",
    )
    ax_shift.grid(alpha=0.25)
    ax_shift.legend(fontsize=8)

    frequency_mhz = frequency_scan["frequencies"] / 1e6
    for rise_index, rise_time in enumerate(frequency_scan["rise_times"]):
        ax_frequency.plot(
            frequency_mhz,
            frequency_scan["slopes"][rise_index],
            label=f"{1e9*rise_time:.2f} ns edge",
        )
    ax_frequency.axhline(-0.02, color="tab:red", linestyle="--")
    ax_frequency.axhline(0.0, color="black", linewidth=0.8)
    ax_frequency.set(
        xlabel="modulation frequency (MHz)",
        ylabel="post-interface amplitude slope / period",
        title="D  Frequency-edge timing gate",
    )
    ax_frequency.grid(alpha=0.25)
    ax_frequency.legend(fontsize=8)

    for rise_index, rise_time in enumerate(frequency_scan["rise_times"]):
        ax_window.plot(
            frequency_mhz,
            1e6 * frequency_scan["durations"][rise_index],
            label=f"{1e9*rise_time:.2f} ns edge",
        )
        failed = ~frequency_scan["basic_pass"][rise_index]
        ax_window.scatter(
            frequency_mhz[failed],
            1e6 * frequency_scan["durations"][rise_index, failed],
            marker="x",
            s=20,
        )
    ax_window.axhline(2.0, color="tab:red", linestyle="--", label="2 us window")
    ax_window.set(
        xlabel="modulation frequency (MHz)",
        ylabel="programmed waveform duration (us)",
        title="E  Slower drive trades edge margin for duration",
    )
    ax_window.grid(alpha=0.25)
    ax_window.legend(fontsize=7.5)

    robust_counts = np.sum(seed_scan["robust"], axis=1)
    summary_lines = [
        "F  Third-stage decision",
        "",
        "Joint surrogate: 0.25 ns compensated edge,",
        "0.02% state-index and optical-time errors,",
        "0.02 amplitude-loss exponent per period.",
        "",
        f"robust seeds (clean/subcritical/target): {robust_counts.tolist()}",
        f"recommended true i.i.d. seeds: {recommended}",
        f"interface tracking slope: {shift_scan['fit_slope']:.4f}",
        "",
        "Timing-only maximum frequency by edge:",
    ]
    for rise_time, maximum, feasible in zip(
        frequency_scan["rise_times"],
        frequency_scan["maximum_frequency"],
        frequency_scan["feasible_bands_with_two_microseconds"],
    ):
        longest = max(feasible, key=lambda band: band[1] - band[0]) if feasible else []
        feasible_text = (
            f"{longest[0]/1e6:.1f}-{longest[1]/1e6:.1f} MHz"
            if longest
            else "none"
        )
        summary_lines.append(
            f"{1e9*rise_time:.2f} ns -> max {maximum/1e6:.1f} MHz; "
            f"with 2 us window: {feasible_text}"
        )
    summary_lines.extend(
        [
            "",
            "STATUS conditional-go; measured dispersion, S parameters",
            "and all-node waveforms are still blocking inputs.",
        ]
    )
    ax_summary.axis("off")
    ax_summary.text(
        0.02,
        0.98,
        "\n".join(summary_lines),
        va="top",
        family="monospace",
        fontsize=9.2,
        linespacing=1.35,
    )

    figure.suptitle(
        "DTL binary-disorder experiment: joint virtual-experiment gate",
        fontsize=15,
    )
    figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.965))
    figure_path = sim.result_path("dtl", "dtl_virtual_experiment_gate.png")
    figure.savefig(figure_path, dpi=220)
    plt.close(figure)

    data_path = sim.result_path("dtl", "dtl_virtual_experiment_gate.npz")
    np.savez_compressed(
        data_path,
        disorder_values=seed_scan["disorder_values"],
        passes=seed_scan["passes"],
        right_slopes=seed_scan["right_slopes"],
        sample_log_ratios=seed_scan["sample_log_ratios"],
        per_seed_pass_fraction=seed_scan["per_seed_pass_fraction"],
        robust=seed_scan["robust"],
        shift_left_cells=shift_scan["left_cells"],
        shift_programmed_periods=shift_scan["programmed_periods"],
        shift_peak_periods=shift_scan["peak_periods"],
        frequencies=frequency_scan["frequencies"],
        rise_times=frequency_scan["rise_times"],
        frequency_slopes=frequency_scan["slopes"],
        frequency_durations=frequency_scan["durations"],
        frequency_basic_pass=frequency_scan["basic_pass"],
    )

    summary = {
        "model_scope": {
            "description": "joint temporal-waveform surrogate, not a 64-cell circuit prediction",
            "joint_budget": {
                "phase_compensated_rise_time_ns": 0.25,
                "state_index_error_sigma_fraction": 0.0002,
                "state_optical_time_error_sigma_fraction": 0.0002,
                "amplitude_loss_exponent_per_period": 0.02,
            },
            "strict_discrimination_rule": {
                "finite_sample_log_ratio": "< 0",
                "maximum_peak_offset_periods": 10.0,
                "minimum_interface_energy_fraction": 0.05,
                "minimum_left_slope": 0.02,
                "maximum_right_slope": STRICT_RIGHT_SLOPE,
            },
        },
        "seed_scan": {
            "disorder_values": seed_scan["disorder_values"].tolist(),
            "num_iid_seeds": int(seed_scan["passes"].shape[1]),
            "num_error_realizations_per_seed": int(
                seed_scan["passes"].shape[2]
            ),
            "robust_seed_counts": robust_counts.tolist(),
            "robust_seed_fractions": (
                robust_counts / seed_scan["passes"].shape[1]
            ).tolist(),
            "recommended_iid_seeds": recommended,
        },
        "interface_shift": {
            "seed": shift_seed,
            "left_cells": shift_scan["left_cells"].tolist(),
            "programmed_periods": shift_scan["programmed_periods"].tolist(),
            "peak_periods": shift_scan["peak_periods"].tolist(),
            "peak_offsets": shift_scan["peak_offsets"].tolist(),
            "fit_slope": shift_scan["fit_slope"],
            "maximum_fit_residual_periods": shift_scan[
                "maximum_fit_residual_periods"
            ],
        },
        "frequency_edge_tradeoff": {
            "sequence_ensemble": "conditioned-balanced seed 47 to isolate timing",
            "acceptance": "left slope >= 0.02 and right slope <= -0.02",
            "rise_times_ns": (1e9 * frequency_scan["rise_times"]).tolist(),
            "maximum_timing_pass_frequency_MHz": (
                np.asarray(frequency_scan["maximum_frequency"]) / 1e6
            ).tolist(),
            "contiguous_feasible_bands_MHz_with_2us_window": [
                [
                    [value / 1e6 for value in interval]
                    for interval in bands
                ]
                for bands in frequency_scan[
                    "feasible_bands_with_two_microseconds"
                ]
            ],
            "caveat": "timing-only scaling; frequency-dependent n_eff, loss and BSF response remain unmeasured",
        },
        "decision": {
            "status": "conditional-go",
            "next_gate": "populate and pass dtl_measurement_bundle_template.json",
        },
    }
    summary_path = sim.result_path("dtl", "dtl_virtual_experiment_gate.json")
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print("DTL joint virtual-experiment gate: conditional-go")
    print(f"robust seed counts clean/subcritical/target: {robust_counts.tolist()}")
    print(f"recommended true i.i.d. seeds: {recommended}")
    print(f"interface-shift tracking slope: {shift_scan['fit_slope']:.6f}")
    print(f"saved {figure_path}")
    print(f"saved {data_path}")
    print(f"saved {summary_path}")


if __name__ == "__main__":
    main()
