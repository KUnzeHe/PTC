"""Fourth-stage effective 64-cell DTL ladder and residence-time gate."""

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


NUM_SPATIAL_CELLS = 64
TARGET_MODE = 11
TARGET_DISORDER = 0.32
RIGHT_PARENT_RATIO = 1.01
RISE_TIME = 0.25e-9

PAPER_DISTRIBUTED_INDUCTANCE = 227.84e-9
PAPER_LOADED_INDUCTANCE = 30e-9
PAPER_BLOCH_IMPEDANCE = 28.33
PAPER_REFERENCE_EPSILON = 168.783755


def device_geometry():
    """Return the paper-anchored effective-ladder reconstruction."""
    return sim.infer_effective_cell_geometry(
        distributed_inductance=PAPER_DISTRIBUTED_INDUCTANCE,
        loaded_inductance=PAPER_LOADED_INDUCTANCE,
        epsilon_eff_reference=PAPER_REFERENCE_EPSILON,
        bloch_impedance=PAPER_BLOCH_IMPEDANCE,
    )


def temporal_scale(modulation_frequency):
    """Return the four-state scale used by the binary-disorder branch."""
    n_high = np.sqrt(300.0)
    n_2_mean = n_high / (1.0 + TARGET_DISORDER)
    n_1 = n_2_mean / RIGHT_PARENT_RATIO
    t_bar = 1.0 / (modulation_frequency * (n_1 + n_2_mean))
    return {
        "modulation_frequency": float(modulation_frequency),
        "n_high": n_high,
        "n_low": n_2_mean * (1.0 - TARGET_DISORDER),
        "n_2_mean": n_2_mean,
        "n_1": n_1,
        "t_bar": t_bar,
    }


def mode_aligned_frequency(geometry):
    """Align the chiral phase point to the finite ladder's mode 11."""
    scale = temporal_scale(130e6)
    frequencies = sim.open_ladder_mode_frequencies(
        NUM_SPATIAL_CELLS,
        geometry["cell_inductance"],
        geometry["cell_capacitance_reference"],
    )
    mode_frequency = frequencies[TARGET_MODE]
    modulation_frequency = (
        4.0
        * mode_frequency
        * scale["n_1"]
        / (scale["n_1"] + scale["n_2_mean"])
    )
    return {
        "mode_frequencies": frequencies,
        "mode_frequency": float(mode_frequency),
        "modulation_frequency": float(modulation_frequency),
        "shift_from_130MHz": float(modulation_frequency - 130e6),
    }


def build_case(
    modulation_frequency,
    disorder_strength,
    seed,
    left_ratio,
    left_cells,
    right_cells,
    balanced_pattern=False,
):
    """Build one temporal sequence and its phase-compensated waveform."""
    scale = temporal_scale(modulation_frequency)
    layers = sim.build_binary_interface_layers(
        left_cells=left_cells,
        right_cells=right_cells,
        n_1=scale["n_1"],
        n_2_left=left_ratio * scale["n_1"],
        n_2_right_mean=scale["n_2_mean"],
        disorder_strength=disorder_strength,
        t_bar=scale["t_bar"],
        random_seed=seed,
        balanced_pattern=balanced_pattern,
    )
    durations = sim.phase_compensated_durations(
        layers["n_layers"], scale["t_bar"], RISE_TIME
    )
    return {
        "scale": scale,
        "layers": layers,
        "durations": durations,
        "interface_time": float(np.sum(durations[: 2 * left_cells])),
        "total_duration": float(np.sum(durations)),
        "sample_log_ratio": float(
            np.mean(
                np.log(
                    layers["n_2"][left_cells:] / scale["n_1"]
                )
            )
        ),
        "left_ratio": float(left_ratio),
        "left_cells": int(left_cells),
        "right_cells": int(right_cells),
        "seed": int(seed),
        "balanced_pattern": bool(balanced_pattern),
    }


def simulate_case(
    case,
    geometry,
    termination,
    series_resistance=0.0,
    samples_per_rise=6,
    maximum_step=40e-12,
):
    """Run one finite-ladder temporal waveform and return causal metrics."""
    sampled = sim.sample_compact_raised_cosine_waveform(
        case["layers"]["n_layers"],
        case["durations"],
        RISE_TIME,
        samples_per_rise=samples_per_rise,
        samples_per_plateau=1,
    )
    capacitance = sim.effective_cell_capacitance(
        sampled["n_segments"] ** 2, geometry["cell_length"]
    )
    initial = sim.open_ladder_traveling_state(
        num_cells=NUM_SPATIAL_CELLS,
        mode_number=TARGET_MODE,
        cell_inductance=geometry["cell_inductance"],
        cell_capacitance=capacitance[0],
    )["state"]
    trajectory = sim.simulate_piecewise_uniform_ladder(
        time_edges=sampled["time_edges"],
        capacitance_segments=capacitance,
        initial_state=initial,
        num_cells=NUM_SPATIAL_CELLS,
        cell_inductance=geometry["cell_inductance"],
        series_resistance=series_resistance,
        left_termination=termination,
        right_termination=termination,
        maximum_step=maximum_step,
    )
    # This is the ladder equivalent of the dimensionless complete-state proxy
    # used by normalized_waveform_energy. Physical energy alone differs by a
    # state-dependent factor C(t) and cannot be compared to the earlier gate.
    capacitance_at_edges = np.mean(
        trajectory["capacitance_at_edges"], axis=1
    )
    energy_proxy = (
        trajectory["energy"] * capacitance_at_edges / capacitance[0]
    )
    reference_period = 1.0 / case["scale"]["modulation_frequency"] if (
        "modulation_frequency" in case["scale"]
    ) else None
    if reference_period is None:
        reference_period = (
            case["scale"]["t_bar"]
            * (case["scale"]["n_1"] + case["scale"]["n_2_mean"])
        )
    early = sim.causal_interface_metrics(
        trajectory["time"],
        energy_proxy,
        case["interface_time"],
        reference_period,
        fit_periods=8.0,
    )
    sustained = sim.causal_interface_metrics(
        trajectory["time"],
        energy_proxy,
        case["interface_time"],
        reference_period,
        fit_periods=18.0,
    )
    early_pass = sim.causal_readout_pass(
        early, maximum_right_slope=-0.08
    )
    sustained_pass = sim.causal_readout_pass(sustained)
    return {
        "time": trajectory["time"],
        "energy_proxy": energy_proxy,
        "early": early,
        "sustained": sustained,
        "early_pass": bool(early_pass),
        "sustained_pass": bool(sustained_pass),
        "combined_pass": bool(
            case["sample_log_ratio"] < 0.0
            and early_pass
            and sustained_pass
        ),
    }


def static_loss_scan(geometry):
    """Scan mode-11 lifetime over terminal and series-loss assumptions."""
    terminations = [np.inf, 100.0, 50.0, 28.33]
    labels = ["open", "100 ohm", "50 ohm", "28.33 ohm"]
    series_resistances = np.array([0.0, 0.10, 0.25, 0.50, 1.00])
    lifetime = np.empty((len(terminations), series_resistances.size))
    quality = np.empty_like(lifetime)
    pole_frequency = np.empty_like(lifetime)
    for termination_index, termination in enumerate(terminations):
        for resistance_index, resistance in enumerate(series_resistances):
            pole = sim.ladder_modal_pole(
                num_cells=NUM_SPATIAL_CELLS,
                cell_inductance=geometry["cell_inductance"],
                cell_capacitance=geometry["cell_capacitance_reference"],
                target_frequency=65e6,
                series_resistance=float(resistance),
                left_termination=termination,
                right_termination=termination,
            )
            lifetime[termination_index, resistance_index] = pole[
                "amplitude_time_constant"
            ]
            quality[termination_index, resistance_index] = pole[
                "quality_factor"
            ]
            pole_frequency[termination_index, resistance_index] = pole[
                "frequency"
            ]
    return {
        "terminations": terminations,
        "termination_labels": labels,
        "series_resistances": series_resistances,
        "amplitude_lifetime": lifetime,
        "quality_factor": quality,
        "pole_frequency": pole_frequency,
    }


def scan_compact_ensembles(modulation_frequency, geometry, num_seeds=64):
    """Compare target and subcritical true-i.i.d. compact sequences."""
    disorder_values = np.array([0.10, TARGET_DISORDER])
    shape = (disorder_values.size, num_seeds)
    log_ratio = np.empty(shape)
    early_right_slope = np.empty(shape)
    sustained_right_slope = np.empty(shape)
    peak_offset = np.empty(shape)
    combined_pass = np.zeros(shape, dtype=bool)
    interface_weight = np.empty(shape)
    pair_splitting = np.empty(shape)
    center_offset = np.empty(shape)

    for disorder_index, disorder_strength in enumerate(disorder_values):
        for seed in range(num_seeds):
            case = build_case(
                modulation_frequency=modulation_frequency,
                disorder_strength=float(disorder_strength),
                seed=seed,
                left_ratio=1.20,
                left_cells=12,
                right_cells=32,
                balanced_pattern=False,
            )
            run = simulate_case(
                case,
                geometry,
                termination=50.0,
                series_resistance=0.0,
                samples_per_rise=6,
                maximum_step=50e-12,
            )
            analysis = sim.analyze_interface_mode(
                case["layers"]["n_1"],
                case["layers"]["n_2"],
                case["layers"]["interface_site"],
            )
            log_ratio[disorder_index, seed] = case["sample_log_ratio"]
            early_right_slope[disorder_index, seed] = run["early"][
                "right_amplitude_slope_per_period"
            ]
            sustained_right_slope[disorder_index, seed] = run[
                "sustained"
            ]["right_amplitude_slope_per_period"]
            peak_offset[disorder_index, seed] = run["early"][
                "peak_offset_periods"
            ]
            interface_weight[disorder_index, seed] = analysis[
                "interface_weight"
            ]
            pair_splitting[disorder_index, seed] = analysis["pair_splitting"]
            center_offset[disorder_index, seed] = (
                analysis["center"] - case["layers"]["interface_site"]
            )
            combined_pass[disorder_index, seed] = bool(
                run["combined_pass"]
                and analysis["interface_weight"] >= 0.15
                and analysis["pair_splitting"] <= 0.01
            )

    target_index = 1
    ranking = sorted(
        np.flatnonzero(combined_pass[target_index]).tolist(),
        key=lambda seed: (
            interface_weight[target_index, seed],
            -abs(center_offset[target_index, seed]),
            -pair_splitting[target_index, seed],
        ),
        reverse=True,
    )
    recommended = ranking[:5]
    return {
        "disorder_values": disorder_values,
        "log_ratio": log_ratio,
        "early_right_slope": early_right_slope,
        "sustained_right_slope": sustained_right_slope,
        "peak_offset": peak_offset,
        "combined_pass": combined_pass,
        "interface_weight": interface_weight,
        "pair_splitting": pair_splitting,
        "center_offset": center_offset,
        "recommended_seeds": recommended,
    }


def high_resolution_seed_check(modulation_frequency, geometry, seeds):
    """Recheck shortlisted compact seeds and explicit negative controls."""
    checks = []
    cases = [
        ("clean", 0.0, 0, False),
        ("balanced-subcritical", 0.10, 47, True),
    ]
    cases.extend(("target", TARGET_DISORDER, int(seed), False) for seed in seeds)
    for label, disorder_strength, seed, balanced in cases:
        case = build_case(
            modulation_frequency=modulation_frequency,
            disorder_strength=disorder_strength,
            seed=seed,
            left_ratio=1.20,
            left_cells=12,
            right_cells=32,
            balanced_pattern=balanced,
        )
        run = simulate_case(
            case,
            geometry,
            termination=50.0,
            series_resistance=0.0,
            samples_per_rise=12,
            maximum_step=25e-12,
        )
        checks.append({"label": label, "case": case, "run": run})
    return checks


def selected_seed_loss_check(modulation_frequency, geometry, seed):
    """Check whether compact-case classification survives series resistance."""
    resistances = np.array([0.0, 0.10, 0.25, 0.50, 1.00])
    early_slope = np.empty(resistances.size)
    sustained_slope = np.empty(resistances.size)
    passes = np.zeros(resistances.size, dtype=bool)
    case = build_case(
        modulation_frequency=modulation_frequency,
        disorder_strength=TARGET_DISORDER,
        seed=seed,
        left_ratio=1.20,
        left_cells=12,
        right_cells=32,
        balanced_pattern=False,
    )
    for index, resistance in enumerate(resistances):
        run = simulate_case(
            case,
            geometry,
            termination=50.0,
            series_resistance=float(resistance),
            samples_per_rise=10,
            maximum_step=30e-12,
        )
        early_slope[index] = run["early"][
            "right_amplitude_slope_per_period"
        ]
        sustained_slope[index] = run["sustained"][
            "right_amplitude_slope_per_period"
        ]
        passes[index] = run["combined_pass"]
    return {
        "series_resistances": resistances,
        "early_right_slope": early_slope,
        "sustained_right_slope": sustained_slope,
        "passes": passes,
    }


def _finite_or_none(value):
    return None if not np.isfinite(value) else float(value)


def _metrics_for_json(metrics):
    return {
        key: (int(value) if key == "peak_index" else float(value))
        for key, value in metrics.items()
    }


def main():
    geometry = device_geometry()
    alignment = mode_aligned_frequency(geometry)
    modulation_frequency = alignment["modulation_frequency"]
    scale = temporal_scale(modulation_frequency)
    scale["modulation_frequency"] = modulation_frequency

    wavelength_count = sim.guided_wavelength_count(
        NUM_SPATIAL_CELLS,
        geometry["cell_length"],
        geometry["phase_index_reference"],
        65e6,
    )
    cutoff_frequency = 1.0 / (
        np.pi
        * np.sqrt(
            geometry["cell_inductance"]
            * geometry["cell_capacitance_reference"]
        )
    )
    loss_scan = static_loss_scan(geometry)
    ensemble = scan_compact_ensembles(modulation_frequency, geometry)
    recommended = ensemble["recommended_seeds"]
    if not recommended:
        raise RuntimeError("No compact true-i.i.d. seed passed the ladder gate.")
    high_resolution = high_resolution_seed_check(
        modulation_frequency, geometry, recommended
    )
    robust_recommended = [
        entry["case"]["seed"]
        for entry in high_resolution
        if entry["label"] == "target" and entry["run"]["combined_pass"]
    ]
    if not robust_recommended:
        raise RuntimeError("No shortlisted seed survived high-resolution recheck.")
    selected_seed = robust_recommended[0]
    resistance_check = selected_seed_loss_check(
        modulation_frequency, geometry, selected_seed
    )

    original = build_case(
        modulation_frequency,
        TARGET_DISORDER,
        seed=47,
        left_ratio=1.08,
        left_cells=48,
        right_cells=96,
        balanced_pattern=True,
    )
    original["scale"]["modulation_frequency"] = modulation_frequency
    original_open = simulate_case(
        original,
        geometry,
        termination=np.inf,
        samples_per_rise=10,
        maximum_step=25e-12,
    )
    original_50 = simulate_case(
        original,
        geometry,
        termination=50.0,
        samples_per_rise=10,
        maximum_step=25e-12,
    )

    compact_target = next(
        entry
        for entry in high_resolution
        if entry["label"] == "target"
        and entry["case"]["seed"] == selected_seed
    )
    compact_clean = high_resolution[0]
    compact_subcritical = high_resolution[1]

    left_period_original = (
        scale["t_bar"] * scale["n_1"] * (1.0 + 1.08)
    )
    left_period_compact = (
        scale["t_bar"] * scale["n_1"] * (1.0 + 1.20)
    )
    fifty_ohm_pole = sim.ladder_modal_pole(
        NUM_SPATIAL_CELLS,
        geometry["cell_inductance"],
        geometry["cell_capacitance_reference"],
        alignment["mode_frequency"],
        left_termination=50.0,
        right_termination=50.0,
    )
    analytic_net_growth = {
        "original": float(
            np.log(1.08)
            - fifty_ohm_pole["amplitude_decay_rate"]
            * left_period_original
        ),
        "compact": float(
            np.log(1.20)
            - fifty_ohm_pole["amplitude_decay_rate"]
            * left_period_compact
        ),
    }

    figure, axes = plt.subplots(2, 3, figsize=(16.2, 9.6))
    ax_dispersion, ax_lifetime, ax_net, ax_trace, ax_ensemble, ax_summary = axes.ravel()

    modes = np.arange(NUM_SPATIAL_CELLS)
    ax_dispersion.plot(modes[1:], alignment["mode_frequencies"][1:] / 1e6)
    ax_dispersion.scatter(
        [TARGET_MODE], [alignment["mode_frequency"] / 1e6], color="tab:red", zorder=3
    )
    ax_dispersion.axhline(65.0, color="0.4", linestyle="--", label="65 MHz target")
    ax_dispersion.set(
        xlabel="open-ladder mode number",
        ylabel="frequency (MHz)",
        title="A  Finite-cell dispersion",
        xlim=(1, 25),
        ylim=(0, 150),
    )
    ax_dispersion.grid(alpha=0.25)
    ax_dispersion.legend(fontsize=8)

    lifetime_ns = 1e9 * loss_scan["amplitude_lifetime"]
    finite_lifetime = np.where(np.isfinite(lifetime_ns), lifetime_ns, 2e3)
    image = ax_lifetime.imshow(
        np.log10(finite_lifetime),
        aspect="auto",
        origin="lower",
        cmap="viridis",
    )
    ax_lifetime.set_xticks(
        np.arange(loss_scan["series_resistances"].size),
        [f"{value:.2g}" for value in loss_scan["series_resistances"]],
    )
    ax_lifetime.set_yticks(
        np.arange(len(loss_scan["termination_labels"])),
        loss_scan["termination_labels"],
    )
    ax_lifetime.set(
        xlabel="series resistance per cell (ohm)",
        ylabel="terminal model",
        title="B  Mode-11 amplitude residence time",
    )
    colorbar = figure.colorbar(image, ax=ax_lifetime, fraction=0.046)
    colorbar.set_label("log10 lifetime (ns); open lossless capped")

    net_original = np.log(1.08) - left_period_original / loss_scan[
        "amplitude_lifetime"
    ]
    net_compact = np.log(1.20) - left_period_compact / loss_scan[
        "amplitude_lifetime"
    ]
    terminal_index = loss_scan["termination_labels"].index("50 ohm")
    ax_net.plot(
        loss_scan["series_resistances"],
        net_original[terminal_index],
        "o-",
        label="48/96, R_L=1.08",
    )
    ax_net.plot(
        loss_scan["series_resistances"],
        net_compact[terminal_index],
        "o-",
        label="12/32, R_L=1.20",
    )
    ax_net.axhline(0.0, color="black", linewidth=0.8)
    ax_net.set(
        xlabel="series resistance per cell (ohm)",
        ylabel="left growth minus static leakage / cell",
        title="C  Why the compact waveform is needed at 50 ohm",
    )
    ax_net.grid(alpha=0.25)
    ax_net.legend(fontsize=8)

    trace_entries = [
        ("original, open", original, original_open, "tab:blue"),
        ("original, 50 ohm", original, original_50, "tab:red"),
        (
            f"compact target seed {selected_seed}, 50 ohm",
            compact_target["case"],
            compact_target["run"],
            "tab:green",
        ),
        (
            "compact clean control, 50 ohm",
            compact_clean["case"],
            compact_clean["run"],
            "0.45",
        ),
    ]
    for label, case, run, color in trace_entries:
        coordinate = (
            run["time"] - case["interface_time"]
        ) * modulation_frequency
        amplitude = np.sqrt(run["energy_proxy"] / run["energy_proxy"][0])
        ax_trace.semilogy(coordinate, amplitude, label=label, color=color)
    ax_trace.axvline(0.0, color="black", linewidth=0.8)
    ax_trace.set(
        xlabel="time from programmed interface (modulation periods)",
        ylabel="normalized complete-state amplitude proxy",
        title="D  Finite-ladder causal readout",
        xlim=(-15, 25),
    )
    ax_trace.grid(alpha=0.25)
    ax_trace.legend(fontsize=7.4)

    colors = ["tab:orange", "tab:blue"]
    labels = ["subcritical W=0.10", "target W=0.32"]
    for index, (color, label) in enumerate(zip(colors, labels)):
        passed = ensemble["combined_pass"][index]
        ax_ensemble.scatter(
            ensemble["log_ratio"][index, ~passed],
            ensemble["sustained_right_slope"][index, ~passed],
            s=22,
            alpha=0.55,
            color=color,
            label=label,
        )
        ax_ensemble.scatter(
            ensemble["log_ratio"][index, passed],
            ensemble["sustained_right_slope"][index, passed],
            s=42,
            marker="o",
            facecolors="none",
            edgecolors="black",
        )
    ax_ensemble.axvline(0.0, color="black", linewidth=0.8)
    ax_ensemble.axhline(-0.02, color="tab:red", linestyle="--")
    ax_ensemble.set(
        xlabel="finite-sample right log-ratio",
        ylabel="sustained post-peak amplitude slope / period",
        title="E  Compact true-i.i.d. ensemble gate",
    )
    ax_ensemble.grid(alpha=0.25)
    ax_ensemble.legend(fontsize=8)

    pass_counts = np.sum(ensemble["combined_pass"], axis=1)
    summary_lines = [
        "F  Fourth-stage decision",
        "",
        f"inferred cell length: {1e3*geometry['cell_length']:.2f} mm",
        f"64-cell length at 65 MHz: {wavelength_count:.2f} guided wavelengths",
        f"mode 11: {alignment['mode_frequency']/1e6:.3f} MHz",
        f"phase-aligned modulation: {modulation_frequency/1e6:.3f} MHz",
        "",
        f"50-ohm lifetime (Rseries=0): {1e9*fifty_ohm_pole['amplitude_time_constant']:.1f} ns",
        f"net left exponent original/compact: {analytic_net_growth['original']:.3f} / {analytic_net_growth['compact']:.3f}",
        f"compact pass counts W=0.10/0.32: {pass_counts.tolist()} of 64",
        f"high-resolution compact seeds: {robust_recommended}",
        "",
        "Original 48/96 waveform is not viable on the simple 50-ohm",
        "finite-line surrogate. Use 12/32, R_L=1.20 as the pilot,",
        "or isolate/weakly couple the line during a longer sequence.",
        "STATUS conditional-go; component-resolved calibration still required.",
    ]
    ax_summary.axis("off")
    ax_summary.text(
        0.02,
        0.98,
        "\n".join(summary_lines),
        va="top",
        family="monospace",
        fontsize=9.0,
        linespacing=1.34,
    )

    figure.suptitle(
        "DTL binary-disorder experiment: effective 64-cell ladder gate",
        fontsize=15,
    )
    figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.965))
    figure_path = sim.result_path("dtl", "dtl_64cell_ladder_gate.png")
    figure.savefig(figure_path, dpi=220)
    plt.close(figure)

    data_path = sim.result_path("dtl", "dtl_64cell_ladder_gate.npz")
    np.savez_compressed(
        data_path,
        mode_frequencies=alignment["mode_frequencies"],
        series_resistances=loss_scan["series_resistances"],
        amplitude_lifetime=loss_scan["amplitude_lifetime"],
        quality_factor=loss_scan["quality_factor"],
        pole_frequency=loss_scan["pole_frequency"],
        disorder_values=ensemble["disorder_values"],
        log_ratio=ensemble["log_ratio"],
        early_right_slope=ensemble["early_right_slope"],
        sustained_right_slope=ensemble["sustained_right_slope"],
        peak_offset=ensemble["peak_offset"],
        combined_pass=ensemble["combined_pass"],
        interface_weight=ensemble["interface_weight"],
        pair_splitting=ensemble["pair_splitting"],
        center_offset=ensemble["center_offset"],
        selected_series_resistances=resistance_check["series_resistances"],
        selected_early_right_slope=resistance_check["early_right_slope"],
        selected_sustained_right_slope=resistance_check["sustained_right_slope"],
        selected_loss_passes=resistance_check["passes"],
    )

    summary = {
        "model_scope": {
            "description": "effective 64-cell LC ladder in capacitor-charge/series-current states",
            "paper_reported_inputs": {
                "distributed_inductance_H_per_m": PAPER_DISTRIBUTED_INDUCTANCE,
                "loaded_inductance_H": PAPER_LOADED_INDUCTANCE,
                "reference_long_wave_bloch_impedance_ohm": PAPER_BLOCH_IMPEDANCE,
                "num_spatial_cells": NUM_SPATIAL_CELLS,
            },
            "inferred_not_reported": [
                "cell length from long-wave impedance",
                "effective cell capacitance from epsilon_eff",
            ],
            "not_identified": [
                "C(V,f) and bias-dependent series resistance",
                "BSF and bias-network transient response",
                "microstrip and transition-section parasitics",
                "state-dependent spatial nonuniformity",
            ],
        },
        "geometry_and_dispersion": {
            "cell_length_mm": 1e3 * geometry["cell_length"],
            "cell_inductance_nH": 1e9 * geometry["cell_inductance"],
            "reference_cell_capacitance_pF": 1e12
            * geometry["cell_capacitance_reference"],
            "relative_permeability": geometry["relative_permeability"],
            "phase_index_reference": geometry["phase_index_reference"],
            "guided_wavelengths_in_64_cells_at_65MHz": wavelength_count,
            "discrete_cutoff_MHz": cutoff_frequency / 1e6,
            "nearest_mode": TARGET_MODE,
            "nearest_mode_frequency_MHz": alignment["mode_frequency"] / 1e6,
            "mode_detuning_from_65MHz_percent": 100.0
            * (alignment["mode_frequency"] / 65e6 - 1.0),
            "recommended_phase_aligned_modulation_MHz": modulation_frequency
            / 1e6,
            "shift_from_130MHz_MHz": alignment["shift_from_130MHz"] / 1e6,
        },
        "static_residence_time": {
            "termination_labels": loss_scan["termination_labels"],
            "series_resistance_ohm_per_cell": loss_scan[
                "series_resistances"
            ].tolist(),
            "amplitude_lifetime_ns": [
                [_finite_or_none(1e9 * value) for value in row]
                for row in loss_scan["amplitude_lifetime"]
            ],
            "fifty_ohm_zero_series_resistance_lifetime_ns": 1e9
            * fifty_ohm_pole["amplitude_time_constant"],
            "analytic_left_net_exponent_per_cell": analytic_net_growth,
        },
        "sequence_redesign": {
            "original": {
                "left_ratio": 1.08,
                "left_cells": 48,
                "right_cells": 96,
                "interface_time_ns": 1e9 * original["interface_time"],
                "total_duration_us": 1e6 * original["total_duration"],
                "open_combined_pass": original_open["combined_pass"],
                "fifty_ohm_combined_pass": original_50["combined_pass"],
            },
            "compact_pilot": {
                "left_ratio": 1.20,
                "left_cells": 12,
                "right_cells": 32,
                "selected_seed": selected_seed,
                "recommended_high_resolution_seeds": robust_recommended,
                "interface_time_ns": 1e9
                * compact_target["case"]["interface_time"],
                "total_duration_us": 1e6
                * compact_target["case"]["total_duration"],
                "selected_sample_log_ratio": compact_target["case"][
                    "sample_log_ratio"
                ],
                "selected_early_metrics": _metrics_for_json(
                    compact_target["run"]["early"]
                ),
                "selected_sustained_metrics": _metrics_for_json(
                    compact_target["run"]["sustained"]
                ),
                "selected_series_resistance_ohm_per_cell": resistance_check[
                    "series_resistances"
                ].tolist(),
                "selected_series_resistance_passes": resistance_check[
                    "passes"
                ].tolist(),
            },
        },
        "ensemble_gate": {
            "num_true_iid_seeds_per_case": int(
                ensemble["log_ratio"].shape[1]
            ),
            "disorder_values": ensemble["disorder_values"].tolist(),
            "finite_negative_log_ratio_counts": np.sum(
                ensemble["log_ratio"] < 0.0, axis=1
            ).tolist(),
            "full_pass_counts": pass_counts.tolist(),
            "rule": {
                "finite_sample_log_ratio": "< 0",
                "early_right_slope": "<= -0.08 per period",
                "sustained_right_slope": "<= -0.02 per period",
                "interface_weight": ">= 0.15",
                "pair_splitting": "<= 0.01",
            },
            "balanced_subcritical_control": {
                "sample_log_ratio": compact_subcritical["case"][
                    "sample_log_ratio"
                ],
                "full_pass": compact_subcritical["run"]["combined_pass"],
            },
            "clean_control": {
                "sample_log_ratio": compact_clean["case"][
                    "sample_log_ratio"
                ],
                "full_pass": compact_clean["run"]["combined_pass"],
            },
        },
        "decision": {
            "status": "conditional-go-with-sequence-redesign",
            "primary_pilot": "50-ohm linear DTL with mode-aligned 129.24 MHz drive and compact 12/32, R_L=1.20 sequence",
            "publication_strength_option": "switchable weak coupling or ring/storage configuration for a longer temporal chain",
            "blocking_next_input": "measured four-state S parameters, C(V,f)/loss, and 64-node waveforms",
            "warning": "the compact waveform is not accepted from a temporal peak alone; finite-sample sign, early+sustained slopes, ideal finite-chain mode, controls, and multiple pre-registered seeds are all mandatory",
        },
    }
    summary_path = sim.result_path("dtl", "dtl_64cell_ladder_gate.json")
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print("DTL 64-cell ladder gate: conditional-go-with-sequence-redesign")
    print(
        f"cell length {1e3*geometry['cell_length']:.3f} mm; "
        f"mode 11 {alignment['mode_frequency']/1e6:.3f} MHz"
    )
    print(f"phase-aligned modulation {modulation_frequency/1e6:.3f} MHz")
    print(f"compact full-pass counts W=0.10/0.32: {pass_counts.tolist()}")
    print(f"recommended compact true-i.i.d. seeds: {robust_recommended}")
    print(f"saved {figure_path}")
    print(f"saved {data_path}")
    print(f"saved {summary_path}")


if __name__ == "__main__":
    main()
