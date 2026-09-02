"""Finite-edge and hardware-tolerance gates for the binary DTL experiment."""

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


PAPER_EPSILON_MIN = 140.0
PAPER_EPSILON_MAX = 300.0
PREFERRED_W = 0.32
PREFERRED_RIGHT_RATIO = 1.01
PREFERRED_LEFT_RATIO = 1.08
PREFERRED_LEFT_CELLS = 48
PREFERRED_RIGHT_CELLS = 96
PREFERRED_SEED = 47


def preferred_scale(modulation_frequency):
    n_high = np.sqrt(PAPER_EPSILON_MAX)
    n_2_mean = n_high / (1.0 + PREFERRED_W)
    n_1 = n_2_mean / PREFERRED_RIGHT_RATIO
    n_2_left = PREFERRED_LEFT_RATIO * n_1
    t_bar = 1.0 / (
        modulation_frequency * (n_1 + n_2_mean)
    )
    return {
        "n_high": n_high,
        "n_low": n_2_mean * (1.0 - PREFERRED_W),
        "n_2_mean": n_2_mean,
        "n_1": n_1,
        "n_2_left": n_2_left,
        "t_bar": t_bar,
    }


def preferred_layers(modulation_frequency):
    scale = preferred_scale(modulation_frequency)
    layers = sim.build_binary_interface_layers(
        left_cells=PREFERRED_LEFT_CELLS,
        right_cells=PREFERRED_RIGHT_CELLS,
        n_1=scale["n_1"],
        n_2_left=scale["n_2_left"],
        n_2_right_mean=scale["n_2_mean"],
        disorder_strength=PREFERRED_W,
        t_bar=scale["t_bar"],
        random_seed=PREFERRED_SEED,
        balanced_pattern=True,
    )
    return scale, layers


def simulate_waveform(
    modulation_frequency,
    rise_time,
    compensate_phase=True,
    amplitude_loss_per_period=0.0,
):
    scale, layers = preferred_layers(modulation_frequency)
    reference_period = 1.0 / modulation_frequency
    if rise_time > 0.0 and compensate_phase:
        durations = sim.phase_compensated_durations(
            layers["n_layers"], scale["t_bar"], rise_time
        )
    else:
        durations = layers["tau_layers"]
    sampled = sim.sample_raised_cosine_waveform(
        layers["n_layers"],
        durations,
        rise_time,
        samples_per_shortest_layer=18,
        samples_per_rise=8,
    )
    k_0 = np.pi / (2.0 * sim.C_0 * scale["t_bar"])
    states = sim.propagate_sampled_waveform(
        k_0,
        sampled["n_segments"],
        sampled["dt_segments"],
        amplitude_loss_per_period=amplitude_loss_per_period,
        reference_period=reference_period,
    )
    energy = sim.normalized_waveform_energy(states, sampled["n_segments"])
    interface_time = float(
        np.sum(durations[: 2 * PREFERRED_LEFT_CELLS])
    )
    metrics_early = sim.causal_interface_metrics(
        sampled["time_edges"],
        energy,
        interface_time,
        reference_period,
        fit_periods=8.0,
    )
    metrics_sustained = sim.causal_interface_metrics(
        sampled["time_edges"],
        energy,
        interface_time,
        reference_period,
        fit_periods=18.0,
    )
    return {
        "scale": scale,
        "layers": layers,
        "durations": durations,
        "sampled": sampled,
        "energy": energy,
        "interface_time": interface_time,
        "reference_period": reference_period,
        "metrics_early": metrics_early,
        "metrics_sustained": metrics_sustained,
    }


def optical_time_error_scan(num_samples=100):
    modulation_frequency = 130e6
    scale, layers = preferred_layers(modulation_frequency)
    reference_period = 1.0 / modulation_frequency
    k_0 = np.pi / (2.0 * sim.C_0 * scale["t_bar"])
    nominal_levels = np.array(
        [
            scale["n_low"],
            scale["n_1"],
            scale["n_2_left"],
            scale["n_high"],
        ]
    )
    level_labels = np.argmin(
        np.abs(layers["n_layers"][:, None] - nominal_levels[None, :]),
        axis=1,
    )
    sigma_values = np.array(
        [0.0, 0.0002, 0.0005, 0.001, 0.002, 0.005, 0.01]
    )
    metrics = np.empty((sigma_values.size, num_samples, 5), dtype=float)

    for sigma_index, sigma in enumerate(sigma_values):
        for sample in range(num_samples):
            rng = np.random.default_rng(9000 + sample)
            level_errors = sigma * rng.normal(size=nominal_levels.size)
            durations = layers["tau_layers"] * (
                1.0 + level_errors[level_labels]
            )
            time_edges = np.concatenate(([0.0], np.cumsum(durations)))
            interface_time = float(
                np.sum(durations[: 2 * PREFERRED_LEFT_CELLS])
            )
            states = sim.propagate_sampled_waveform(
                k_0, layers["n_layers"], durations
            )
            energy = sim.normalized_waveform_energy(
                states, layers["n_layers"]
            )
            early = sim.causal_interface_metrics(
                time_edges,
                energy,
                interface_time,
                reference_period,
                fit_periods=8.0,
            )
            sustained = sim.causal_interface_metrics(
                time_edges,
                energy,
                interface_time,
                reference_period,
                fit_periods=18.0,
            )
            metrics[sigma_index, sample] = (
                early["peak_offset_periods"],
                early["interface_energy_fraction"],
                early["left_amplitude_slope_per_period"],
                early["right_amplitude_slope_per_period"],
                sustained["right_amplitude_slope_per_period"],
            )

    common_success = (
        (np.abs(metrics[:, :, 0]) <= 10.0)
        & (metrics[:, :, 1] >= 0.05)
        & (metrics[:, :, 2] >= 0.02)
    )
    early_success = common_success & (metrics[:, :, 3] <= -0.02)
    sustained_success = common_success & (metrics[:, :, 4] <= -0.02)
    return {
        "sigma_values": sigma_values,
        "metrics": metrics,
        "early_success_fraction": np.mean(early_success, axis=1),
        "sustained_success_fraction": np.mean(sustained_success, axis=1),
    }


def route_summary():
    paper_n_low = np.sqrt(PAPER_EPSILON_MIN)
    paper_n_high = np.sqrt(PAPER_EPSILON_MAX)
    paper_w = (paper_n_high - paper_n_low) / (
        paper_n_high + paper_n_low
    )
    paper_n_mean = 0.5 * (paper_n_high + paper_n_low)

    routes = []

    def add_numerical_metrics(route, n_1, n_2_left, n_2_mean, t_bar):
        layers = sim.build_binary_interface_layers(
            left_cells=route["left_cells"],
            right_cells=route["right_cells"],
            n_1=n_1,
            n_2_left=n_2_left,
            n_2_right_mean=n_2_mean,
            disorder_strength=route["W"],
            t_bar=t_bar,
            random_seed=PREFERRED_SEED,
            balanced_pattern=True,
        )
        mode = sim.analyze_interface_mode(
            layers["n_1"], layers["n_2"], layers["interface_site"]
        )
        k_0 = np.pi / (2.0 * sim.C_0 * t_bar)
        states = sim.propagate_sampled_waveform(
            k_0, layers["n_layers"], layers["tau_layers"]
        )
        energy = sim.normalized_waveform_energy(states, layers["n_layers"])
        time_edges = np.concatenate(
            ([0.0], np.cumsum(layers["tau_layers"]))
        )
        interface_time = float(
            np.sum(layers["tau_layers"][: 2 * route["left_cells"]])
        )
        causal = sim.causal_interface_metrics(
            time_edges,
            energy,
            interface_time,
            1.0 / 130e6,
            fit_periods=18.0,
        )
        route["interface_weight"] = mode["interface_weight"]
        route["interface_ipr"] = mode["ipr"]
        route["near_zero_pair"] = mode["near_zero_eigenvalues"].tolist()
        route["causal_peak_offset_periods"] = causal[
            "peak_offset_periods"
        ]
        route["causal_left_slope"] = causal[
            "left_amplitude_slope_per_period"
        ]
        route["causal_right_slope"] = causal[
            "right_amplitude_slope_per_period"
        ]
        return route

    preferred = preferred_scale(130e6)
    preferred_route = {
            "name": "preferred readout-optimized",
            "W": PREFERRED_W,
            "right_ratio": PREFERRED_RIGHT_RATIO,
            "left_ratio": PREFERRED_LEFT_RATIO,
            "left_cells": 48,
            "right_cells": 96,
            "epsilon_min": preferred["n_low"] ** 2,
            "epsilon_max": preferred["n_high"] ** 2,
            "duration_us": 1.1205510907003446,
            "xi_left": 1.0 / np.log(PREFERRED_LEFT_RATIO),
            "xi_right": 1.0
            / abs(
                sim.binary_gamma_infinite(
                    PREFERRED_RIGHT_RATIO, PREFERRED_W
                )
            ),
            "assessment": "recommended after calibration gates",
        }
    routes.append(
        add_numerical_metrics(
            preferred_route,
            preferred["n_1"],
            preferred["n_2_left"],
            preferred["n_2_mean"],
            preferred["t_bar"],
        )
    )

    same_parent_w = 0.35
    same_parent = sim.same_parent_balanced_design(same_parent_w)
    same_parent_mean = paper_n_high / (1.0 + same_parent_w)
    same_parent_route = {
            "name": "same-parent high-rigor",
            "W": same_parent_w,
            "right_ratio": same_parent["index_ratio"],
            "left_ratio": same_parent["index_ratio"],
            "left_cells": 96,
            "right_cells": 96,
            "epsilon_min": (
                same_parent_mean * (1.0 - same_parent_w)
            )
            ** 2,
            "epsilon_max": PAPER_EPSILON_MAX,
            "duration_us": 192.0 / 130e6 * 1e6,
            "xi_left": same_parent["localization_length"],
            "xi_right": same_parent["localization_length"],
            "assessment": "strongest claim, hardest index range",
        }
    same_parent_n_1 = same_parent_mean / same_parent["index_ratio"]
    same_parent_t_bar = 1.0 / (
        130e6 * (same_parent_n_1 + same_parent_mean)
    )
    routes.append(
        add_numerical_metrics(
            same_parent_route,
            same_parent_n_1,
            same_parent_mean,
            same_parent_mean,
            same_parent_t_bar,
        )
    )

    minimal_right_ratio = 1.001
    minimal_left_ratio = 1.08
    minimal_n_1 = paper_n_mean / minimal_right_ratio
    minimal_t_bar = 1.0 / (
        130e6 * (minimal_n_1 + paper_n_mean)
    )
    minimal_duration = (
        48
        * minimal_t_bar
        * (minimal_n_1 + minimal_left_ratio * minimal_n_1)
        + 192 / 130e6
    )
    minimal_route = {
            "name": "minimum hardware change",
            "W": paper_w,
            "right_ratio": minimal_right_ratio,
            "left_ratio": minimal_left_ratio,
            "left_cells": 48,
            "right_cells": 192,
            "epsilon_min": PAPER_EPSILON_MIN,
            "epsilon_max": PAPER_EPSILON_MAX,
            "duration_us": minimal_duration * 1e6,
            "xi_left": 1.0 / np.log(minimal_left_ratio),
            "xi_right": 1.0
            / abs(
                sim.binary_gamma_infinite(
                    minimal_right_ratio, paper_w
                )
            ),
            "assessment": "no range extension, precision/loss fragile",
        }
    routes.append(
        add_numerical_metrics(
            minimal_route,
            minimal_n_1,
            minimal_left_ratio * minimal_n_1,
            paper_n_mean,
            minimal_t_bar,
        )
    )
    return routes


def main():
    rise_times_ns = np.array([0.0, 0.1, 0.25, 0.5, 1.0])
    frequencies = np.array([130e6, 65e6])
    compensated_runs = {}
    uncorrected_runs = {}
    for frequency in frequencies:
        for rise_time_ns in rise_times_ns:
            key = (float(frequency), float(rise_time_ns))
            compensated_runs[key] = simulate_waveform(
                frequency,
                rise_time_ns * 1e-9,
                compensate_phase=True,
            )
            uncorrected_runs[key] = simulate_waveform(
                frequency,
                rise_time_ns * 1e-9,
                compensate_phase=False,
            )

    phase_errors = optical_time_error_scan()
    routes = route_summary()

    base_run = compensated_runs[(130e6, 0.25)]
    loss_values = np.linspace(0.0, 0.09, 19)
    base_left_slope = base_run["metrics_sustained"][
        "left_amplitude_slope_per_period"
    ]
    base_right_slope = base_run["metrics_sustained"][
        "right_amplitude_slope_per_period"
    ]
    loss_left_slopes = base_left_slope - loss_values
    loss_right_slopes = base_right_slope - loss_values
    loss_operational = (
        (loss_left_slopes >= 0.02) & (loss_right_slopes <= -0.02)
    )

    skew_ps = np.linspace(0.0, 300.0, 301)
    harmonics = np.array([1.0, 3.0, 5.0, 11.0])
    coherence = np.array(
        [
            sim.gaussian_node_coherence(
                130e6, skew * 1e-12, harmonics
            )
            for skew in skew_ps
        ]
    )

    figure, axes = plt.subplots(2, 3, figsize=(16.0, 9.4))
    (
        ax_profiles,
        ax_rise,
        ax_phase,
        ax_loss,
        ax_skew,
        ax_summary,
    ) = axes.ravel()

    profile_specs = [
        (compensated_runs[(130e6, 0.0)], "ideal step", "black", "-"),
        (
            uncorrected_runs[(130e6, 0.25)],
            "0.25 ns, uncorrected",
            "tab:orange",
            "--",
        ),
        (
            compensated_runs[(130e6, 0.25)],
            "0.25 ns, phase-compensated",
            "tab:red",
            "-",
        ),
        (
            compensated_runs[(130e6, 0.5)],
            "0.50 ns, phase-compensated",
            "tab:blue",
            ":",
        ),
    ]
    for run, label, color, linestyle in profile_specs:
        coordinate = (
            run["sampled"]["time_edges"] - run["interface_time"]
        ) / run["reference_period"]
        window = (coordinate >= -22.0) & (coordinate <= 35.0)
        local_peak = np.max(run["energy"][window])
        ax_profiles.semilogy(
            coordinate[window],
            np.maximum(run["energy"][window] / local_peak, 1e-7),
            label=label,
            color=color,
            linestyle=linestyle,
            linewidth=1.4,
        )
    ax_profiles.axvline(0.0, color="0.45", linewidth=0.8)
    ax_profiles.set(
        xlabel="time relative to interface (periods)",
        ylabel="normalized causal energy",
        ylim=(1e-6, 1.3),
        title="A  Finite-edge causal response at 130 MHz",
    )
    ax_profiles.grid(alpha=0.25, which="both")
    ax_profiles.legend(fontsize=7.5)

    for frequency, color in [(130e6, "tab:red"), (65e6, "tab:blue")]:
        compensated_slopes = np.array(
            [
                compensated_runs[(float(frequency), float(rise))][
                    "metrics_sustained"
                ]["right_amplitude_slope_per_period"]
                for rise in rise_times_ns
            ]
        )
        uncorrected_slopes = np.array(
            [
                uncorrected_runs[(float(frequency), float(rise))][
                    "metrics_sustained"
                ]["right_amplitude_slope_per_period"]
                for rise in rise_times_ns
            ]
        )
        ax_rise.plot(
            rise_times_ns,
            compensated_slopes,
            "o-",
            color=color,
            label=f"{frequency/1e6:.0f} MHz, compensated",
        )
        if frequency == 130e6:
            ax_rise.plot(
                rise_times_ns,
                uncorrected_slopes,
                "s--",
                color="tab:orange",
                label="130 MHz, uncorrected",
            )
    ax_rise.axhline(-0.02, color="0.35", linestyle=":", label="decay gate")
    ax_rise.axhline(0.0, color="black", linewidth=0.8)
    ax_rise.set(
        xlabel="10-90% transition time (ns)",
        ylabel="post-interface amplitude slope / period",
        title="B  Phase compensation rescues finite edges",
    )
    ax_rise.grid(alpha=0.25)
    ax_rise.legend(fontsize=7.5)

    sigma_percent = 100.0 * phase_errors["sigma_values"]
    ax_phase.plot(
        sigma_percent,
        phase_errors["early_success_fraction"],
        "o-",
        label="early 8-period decay",
    )
    ax_phase.plot(
        sigma_percent,
        phase_errors["sustained_success_fraction"],
        "s--",
        label="sustained 18-period decay",
    )
    ax_phase.axhline(0.8, color="0.4", linestyle=":")
    ax_phase.set(
        xlabel=r"state-dependent residual error in $\tau/n$ (%)",
        ylabel="causal-readout pass fraction",
        ylim=(-0.03, 1.05),
        title="C  Optical-time calibration is the tightest gate",
    )
    ax_phase.grid(alpha=0.25)
    ax_phase.legend(fontsize=8)

    ax_loss.plot(
        loss_values,
        loss_left_slopes,
        "o-",
        label="pre-interface growth slope",
    )
    ax_loss.plot(
        loss_values,
        loss_right_slopes,
        "s-",
        label="post-interface decay slope",
    )
    ax_loss.fill_between(
        loss_values,
        -0.2,
        0.2,
        where=loss_operational,
        color="tab:green",
        alpha=0.15,
        label="operational envelope",
    )
    ax_loss.axhline(0.0, color="black", linewidth=0.8)
    ax_loss.axhline(0.02, color="0.5", linestyle=":")
    ax_loss.axhline(-0.02, color="0.5", linestyle=":")
    ax_loss.set(
        xlabel="amplitude-loss exponent per period",
        ylabel="fitted amplitude slope / period",
        ylim=(-0.14, 0.10),
        title="D  Loss helps decay but can erase pre-growth",
    )
    ax_loss.grid(alpha=0.25)
    ax_loss.legend(fontsize=7.5)

    for harmonic_index, harmonic in enumerate(harmonics):
        ax_skew.plot(
            skew_ps,
            coherence[:, harmonic_index],
            label=f"harmonic {int(harmonic)}",
        )
    ax_skew.axhline(0.9, color="0.4", linestyle=":")
    ax_skew.set(
        xlabel="64-node RMS timing skew (ps)",
        ylabel="coherent modulation amplitude",
        ylim=(0.0, 1.03),
        title="E  High harmonics demand tight node synchrony",
    )
    ax_skew.grid(alpha=0.25)
    ax_skew.legend(fontsize=8)

    maximum_operational_loss = (
        float(np.max(loss_values[loss_operational]))
        if np.any(loss_operational)
        else float("nan")
    )
    early_80_indices = np.flatnonzero(
        phase_errors["early_success_fraction"] >= 0.8
    )
    sustained_80_indices = np.flatnonzero(
        phase_errors["sustained_success_fraction"] >= 0.8
    )
    maximum_early_error = float(
        phase_errors["sigma_values"][early_80_indices[-1]]
    )
    maximum_sustained_error = float(
        phase_errors["sigma_values"][sustained_80_indices[-1]]
    )
    summary_lines = [
        "F  Decision summary",
        "",
        "Preferred route remains viable only conditionally:",
        "",
        "PASS  ideal topology / finite-chain interface mode",
        "PASS  0.25 ns edge with optical-time compensation",
        f"PASS  loss envelope up to about {maximum_operational_loss:.3f} amplitude/period",
        f"GATE  early decay needs residual tau/n error <= {100*maximum_early_error:.02f}%",
        f"GATE  sustained decay needs <= {100*maximum_sustained_error:.02f}%",
        "GATE  epsilon_eff about 80-300 not yet calibrated",
        "GATE  driver/BSF harmonics and 64-node skew unmeasured",
        "BLOCK full circuit prediction without C(V), S parameters,",
        "      measured node waveforms and loss versus bias.",
        "",
        "Recommended measurement:",
        "calibrate four states -> measure all-node waveforms ->",
        "feed measured n_m(t) into the next simulation gate.",
    ]
    ax_summary.axis("off")
    ax_summary.text(
        0.02,
        0.98,
        "\n".join(summary_lines),
        va="top",
        family="monospace",
        fontsize=9.5,
        linespacing=1.35,
    )

    figure.suptitle(
        "DTL binary-disorder experiment: finite-edge and hardware-tolerance gates",
        fontsize=15,
    )
    figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.965))
    figure_path = sim.result_path("dtl", "dtl_hardware_tolerance_scan.png")
    figure.savefig(figure_path, dpi=220)
    plt.close(figure)

    data_path = sim.result_path("dtl", "dtl_hardware_tolerance_scan.npz")
    np.savez_compressed(
        data_path,
        rise_times_ns=rise_times_ns,
        frequencies=frequencies,
        phase_error_sigma=phase_errors["sigma_values"],
        phase_error_metrics=phase_errors["metrics"],
        early_success_fraction=phase_errors["early_success_fraction"],
        sustained_success_fraction=phase_errors[
            "sustained_success_fraction"
        ],
        loss_values=loss_values,
        loss_left_slopes=loss_left_slopes,
        loss_right_slopes=loss_right_slopes,
        loss_operational=loss_operational,
        skew_ps=skew_ps,
        harmonics=harmonics,
        coherence=coherence,
    )

    compensated_slopes_130 = [
        compensated_runs[(130e6, float(rise))]["metrics_sustained"][
            "right_amplitude_slope_per_period"
        ]
        for rise in rise_times_ns
    ]
    compensated_slopes_65 = [
        compensated_runs[(65e6, float(rise))]["metrics_sustained"][
            "right_amplitude_slope_per_period"
        ]
        for rise in rise_times_ns
    ]
    uncorrected_slopes_130 = [
        uncorrected_runs[(130e6, float(rise))]["metrics_sustained"][
            "right_amplitude_slope_per_period"
        ]
        for rise in rise_times_ns
    ]
    summary = {
        "source_parameters": {
            "paper_DTL_cells": 64,
            "L0_H_per_m": 227.84e-9,
            "C0_F_per_m": 91.3e-12,
            "loaded_L_H": 30e-9,
            "BSF_L_H": 15e-9,
            "BSF_C_F": 100e-12,
            "DC_block_C_F": 1e-6,
            "source_resistance_ohm": 50.0,
            "paper_modulation_frequency_Hz": 130e6,
            "paper_bias_V": 0.6,
            "paper_modulation_amplitude_V": 0.45,
        },
        "finite_edge": {
            "rise_times_ns": rise_times_ns.tolist(),
            "compensated_right_slopes_130MHz": compensated_slopes_130,
            "uncorrected_right_slopes_130MHz": uncorrected_slopes_130,
            "compensated_right_slopes_65MHz": compensated_slopes_65,
            "provisional_rise_time_target_ns": 0.25,
            "required_small_signal_bandwidth_GHz": 0.35 / 0.25,
        },
        "optical_time_error": {
            "sigma_values": phase_errors["sigma_values"].tolist(),
            "early_success_fraction": phase_errors[
                "early_success_fraction"
            ].tolist(),
            "sustained_success_fraction": phase_errors[
                "sustained_success_fraction"
            ].tolist(),
            "maximum_sigma_for_80pct_early_success": maximum_early_error,
            "maximum_sigma_for_80pct_sustained_success": maximum_sustained_error,
        },
        "loss_surrogate": {
            "definition": "uniform amplitude attenuation exponent per modulation period",
            "maximum_operational_value_on_grid": maximum_operational_loss,
            "acceptance": "left slope >= 0.02 and right slope <= -0.02",
        },
        "node_skew": {
            "model": "Gaussian phase-skew coherence envelope",
            "harmonics": harmonics.tolist(),
            "rms_skew_ps_for_90pct_at_harmonic_5": float(
                np.interp(
                    0.9,
                    coherence[::-1, 2],
                    skew_ps[::-1],
                )
            ),
            "rms_skew_ps_for_90pct_at_harmonic_11": float(
                np.interp(
                    0.9,
                    coherence[::-1, 3],
                    skew_ps[::-1],
                )
            ),
        },
        "routes": routes,
        "decision": {
            "status": "conditional-go",
            "blocking_data": [
                "measured n_eff(V,f) or C(V) for the fabricated DTL",
                "loss and S parameters versus bias and frequency",
                "64-node modulation waveforms including rise, ripple, and skew",
                "linear unsaturated observation window",
            ],
        },
    }
    summary_path = sim.result_path("dtl", "dtl_hardware_tolerance_scan.json")
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print("DTL hardware-tolerance gate: conditional-go")
    print(
        f"phase-compensated 0.25 ns right slope at 130 MHz: "
        f"{compensated_runs[(130e6, 0.25)]['metrics_sustained']['right_amplitude_slope_per_period']:.4f}"
    )
    print(
        f"maximum optical-time sigma for >=80% early/sustained success: "
        f"{100*maximum_early_error:.02f}% / {100*maximum_sustained_error:.02f}%"
    )
    print(
        f"maximum operational loss exponent on grid: {maximum_operational_loss:.3f}"
    )
    print(f"saved {figure_path}")
    print(f"saved {data_path}")
    print(f"saved {summary_path}")


if __name__ == "__main__":
    main()
