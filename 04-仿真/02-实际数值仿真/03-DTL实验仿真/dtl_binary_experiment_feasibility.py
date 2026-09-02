"""Co-design a binary-disordered PTC experiment for the Xiong DTL platform."""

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


MODULATION_FREQUENCY = 130e6
REFERENCE_PERIOD = 1.0 / MODULATION_FREQUENCY
PAPER_EPSILON_MIN = 140.0
PAPER_EPSILON_MAX = 300.0
PREFERRED_W = 0.32
PREFERRED_RIGHT_RATIO = 1.01
PREFERRED_LEFT_RATIO = 1.08
PREFERRED_LEFT_CELLS = 48
PREFERRED_RIGHT_CELLS = 96
PREFERRED_SEED = 47


def physical_scale(disorder_strength, right_ratio, left_ratio):
    """Anchor the high binary state to the paper's calibrated upper index."""
    n_high = np.sqrt(PAPER_EPSILON_MAX)
    n_2_mean = n_high / (1.0 + disorder_strength)
    n_1 = n_2_mean / right_ratio
    n_2_left = left_ratio * n_1
    n_low = n_2_mean * (1.0 - disorder_strength)
    t_bar = REFERENCE_PERIOD / (n_1 + n_2_mean)
    return {
        "n_1": n_1,
        "n_2_left": n_2_left,
        "n_2_mean": n_2_mean,
        "n_low": n_low,
        "n_high": n_high,
        "t_bar": t_bar,
    }


def interface_case(
    name,
    left_cells,
    right_cells,
    n_1,
    n_2_left,
    n_2_right_mean,
    disorder_strength,
    t_bar,
    seed,
    balanced_pattern,
):
    """Build and solve one finite temporal-interface candidate."""
    layers = sim.build_binary_interface_layers(
        left_cells=left_cells,
        right_cells=right_cells,
        n_1=n_1,
        n_2_left=n_2_left,
        n_2_right_mean=n_2_right_mean,
        disorder_strength=disorder_strength,
        t_bar=t_bar,
        random_seed=seed,
        balanced_pattern=balanced_pattern,
    )
    analysis = sim.analyze_interface_mode(
        layers["n_1"], layers["n_2"], layers["interface_site"]
    )
    cell_density = analysis["density"][0::2] + analysis["density"][1::2]
    cell_coordinate = (
        np.arange(left_cells + right_cells, dtype=float) - left_cells + 0.5
    )
    return {
        "name": name,
        "layers": layers,
        "analysis": analysis,
        "cell_coordinate": cell_coordinate,
        "cell_density": cell_density,
    }


def seed_screening(scale, balanced_pattern, num_seeds=64):
    """Quantify how often the two lowest modes give a clean interface readout."""
    xi_right = 1.0 / abs(
        sim.binary_gamma_infinite(PREFERRED_RIGHT_RATIO, PREFERRED_W)
    )
    metrics = np.empty((num_seeds, 4), dtype=float)
    for seed in range(num_seeds):
        case = interface_case(
            "seed screen",
            PREFERRED_LEFT_CELLS,
            PREFERRED_RIGHT_CELLS,
            scale["n_1"],
            scale["n_2_left"],
            scale["n_2_mean"],
            PREFERRED_W,
            scale["t_bar"],
            seed,
            balanced_pattern,
        )
        analysis = case["analysis"]
        metrics[seed] = (
            abs(
                analysis["center"]
                - case["layers"]["interface_site"]
            )
            / 2.0,
            analysis["interface_weight"],
            analysis["ipr"],
            analysis["pair_splitting"],
        )
    success = (metrics[:, 0] <= xi_right) & (metrics[:, 1] >= 0.15)
    return metrics, success


def timing_tolerance(preferred_case, scale):
    """Scan independent plateau-duration errors at the chiral target k."""
    sigma_values = np.array([0.0, 0.0025, 0.005, 0.01, 0.02, 0.03, 0.05])
    num_samples = 40
    samples = np.empty((sigma_values.size, num_samples, 4), dtype=float)
    layers = preferred_case["layers"]
    k_0 = np.pi / (2.0 * sim.C_0 * scale["t_bar"])

    for sigma_index, sigma in enumerate(sigma_values):
        for sample in range(num_samples):
            rng = np.random.default_rng(7000 + sample)
            duration_errors = rng.normal(size=layers["tau_layers"].size)
            recurrence = sim.general_recurrence_operator(
                layers["n_layers"],
                layers["tau_layers"] * (1.0 + sigma * duration_errors),
                k_0,
            )
            analysis = sim.analyze_interface_operator(
                recurrence["operator"], layers["interface_site"]
            )
            samples[sigma_index, sample] = (
                analysis["interface_weight"],
                abs(analysis["center"] - layers["interface_site"]) / 2.0,
                analysis["pair_splitting"],
                recurrence["chiral_error_relative"],
            )
    quantiles = np.quantile(samples, [0.1, 0.5, 0.9], axis=1)
    return sigma_values, samples, quantiles


def main():
    paper_n_min = np.sqrt(PAPER_EPSILON_MIN)
    paper_n_max = np.sqrt(PAPER_EPSILON_MAX)
    paper_w = (paper_n_max - paper_n_min) / (paper_n_max + paper_n_min)

    preferred_scale = physical_scale(
        PREFERRED_W, PREFERRED_RIGHT_RATIO, PREFERRED_LEFT_RATIO
    )
    preferred = interface_case(
        "preferred optimized interface",
        PREFERRED_LEFT_CELLS,
        PREFERRED_RIGHT_CELLS,
        preferred_scale["n_1"],
        preferred_scale["n_2_left"],
        preferred_scale["n_2_mean"],
        PREFERRED_W,
        preferred_scale["t_bar"],
        PREFERRED_SEED,
        True,
    )
    clean_control = interface_case(
        "clean-clean control",
        PREFERRED_LEFT_CELLS,
        PREFERRED_RIGHT_CELLS,
        preferred_scale["n_1"],
        preferred_scale["n_2_left"],
        preferred_scale["n_2_mean"],
        0.0,
        preferred_scale["t_bar"],
        PREFERRED_SEED,
        True,
    )

    paper_design = sim.same_parent_balanced_design(paper_w)
    paper_n_mean = 0.5 * (paper_n_min + paper_n_max)
    paper_n_1 = paper_n_mean / paper_design["index_ratio"]
    paper_t_bar = REFERENCE_PERIOD / (paper_n_1 + paper_n_mean)
    paper_case = interface_case(
        "paper range, same parent",
        96,
        96,
        paper_n_1,
        paper_n_mean,
        paper_n_mean,
        paper_w,
        paper_t_bar,
        PREFERRED_SEED,
        True,
    )

    enhanced_w = 0.35
    enhanced_design = sim.same_parent_balanced_design(enhanced_w)
    enhanced_n_mean = paper_n_max / (1.0 + enhanced_w)
    enhanced_n_1 = enhanced_n_mean / enhanced_design["index_ratio"]
    enhanced_t_bar = REFERENCE_PERIOD / (enhanced_n_1 + enhanced_n_mean)
    enhanced_case = interface_case(
        "enhanced range, same parent",
        96,
        96,
        enhanced_n_1,
        enhanced_n_mean,
        enhanced_n_mean,
        enhanced_w,
        enhanced_t_bar,
        PREFERRED_SEED,
        True,
    )

    balanced_seed_metrics, balanced_seed_success = seed_screening(
        preferred_scale, balanced_pattern=True
    )
    iid_seed_metrics, iid_seed_success = seed_screening(
        preferred_scale, balanced_pattern=False
    )
    sigma_values, timing_samples, timing_quantiles = timing_tolerance(
        preferred, preferred_scale
    )

    W_grid = np.linspace(0.08, 0.50, 500)
    same_parent_xi = np.array(
        [
            sim.same_parent_balanced_design(W)["localization_length"]
            for W in W_grid
        ]
    )
    optimized_gamma = np.array(
        [
            sim.binary_gamma_infinite(PREFERRED_RIGHT_RATIO, W)
            for W in W_grid
        ]
    )
    optimized_xi = np.full_like(W_grid, np.nan)
    topological_mask = optimized_gamma < 0.0
    optimized_xi[topological_mask] = 1.0 / np.abs(
        optimized_gamma[topological_mask]
    )

    figure, axes = plt.subplots(2, 2, figsize=(13.0, 9.2))
    ax_design, ax_profile, ax_timing, ax_text = axes.ravel()

    ax_design.plot(W_grid, same_parent_xi, label="same-parent optimum")
    ax_design.plot(
        W_grid,
        optimized_xi,
        label=r"optimized readout ($R_R=1.01$)",
    )
    ax_design.axvline(paper_w, color="0.35", linestyle="--", label="paper range")
    ax_design.axvline(PREFERRED_W, color="tab:red", linestyle=":", label="preferred")
    ax_design.axhline(30.0, color="0.65", linewidth=1.0)
    ax_design.set(
        xlabel="binary modulation strength W",
        ylabel="asymptotic localization length (cells)",
        ylim=(0.0, 140.0),
        title="A  Modulation-depth / readout trade-off",
    )
    ax_design.grid(alpha=0.25)
    ax_design.legend(fontsize=8)

    profile_cases = [paper_case, enhanced_case, preferred, clean_control]
    profile_styles = [
        ("0.45", "--"),
        ("tab:blue", "-"),
        ("tab:red", "-"),
        ("tab:green", ":"),
    ]
    for case, (color, linestyle) in zip(profile_cases, profile_styles):
        normalized_density = case["cell_density"] / np.max(case["cell_density"])
        ax_profile.semilogy(
            case["cell_coordinate"],
            np.maximum(normalized_density, 1e-7),
            color=color,
            linestyle=linestyle,
            label=case["name"],
        )
    ax_profile.axvline(0.0, color="black", linewidth=0.9)
    ax_profile.set(
        xlabel="temporal cell relative to programmed interface",
        ylabel="normalized mapped-state density",
        ylim=(1e-6, 1.4),
        title="B  Finite-chain interface-state readout",
    )
    ax_profile.grid(alpha=0.25, which="both")
    ax_profile.legend(fontsize=7.5)

    timing_percent = 100.0 * sigma_values
    ax_timing.fill_between(
        timing_percent,
        timing_quantiles[0, :, 0],
        timing_quantiles[2, :, 0],
        color="tab:red",
        alpha=0.18,
        label="10-90% range",
    )
    ax_timing.plot(
        timing_percent,
        timing_quantiles[1, :, 0],
        "o-",
        color="tab:red",
        label="interface weight median",
    )
    ax_timing.set(
        xlabel="independent plateau-duration error sigma (%)",
        ylabel="interface-window weight",
        ylim=(0.0, 0.85),
        title="C  Timing-error surrogate (40 realizations)",
    )
    ax_timing.grid(alpha=0.25)
    ax_timing_secondary = ax_timing.twinx()
    ax_timing_secondary.plot(
        timing_percent,
        timing_quantiles[1, :, 3],
        "s--",
        color="tab:blue",
        label="relative chiral error",
    )
    ax_timing_secondary.set_ylabel("relative chiral error", color="tab:blue")
    ax_timing_secondary.tick_params(axis="y", colors="tab:blue")
    handles_1, labels_1 = ax_timing.get_legend_handles_labels()
    handles_2, labels_2 = ax_timing_secondary.get_legend_handles_labels()
    ax_timing.legend(handles_1 + handles_2, labels_1 + labels_2, fontsize=8)

    plateau_indices = np.array(
        [
            preferred_scale["n_low"],
            preferred_scale["n_1"],
            preferred_scale["n_2_left"],
            preferred_scale["n_high"],
        ]
    )
    plateau_durations = preferred_scale["t_bar"] * plateau_indices
    total_duration = (
        PREFERRED_LEFT_CELLS
        * preferred_scale["t_bar"]
        * (preferred_scale["n_1"] + preferred_scale["n_2_left"])
        + PREFERRED_RIGHT_CELLS * REFERENCE_PERIOD
    )
    gamma_left = np.log(PREFERRED_LEFT_RATIO)
    gamma_right = sim.binary_gamma_infinite(
        PREFERRED_RIGHT_RATIO, PREFERRED_W
    )
    summary_text = "\n".join(
        [
            "D  Preferred DTL waveform (simulation gate)",
            "",
            f"effective n states: {', '.join(f'{value:.2f}' for value in plateau_indices)}",
            f"effective epsilon states: {', '.join(f'{value**2:.0f}' for value in plateau_indices)}",
            f"plateau durations: {', '.join(f'{1e9*value:.2f} ns' for value in plateau_durations)}",
            f"left/right cells: {PREFERRED_LEFT_CELLS}/{PREFERRED_RIGHT_CELLS}",
            f"programmed duration: {1e6*total_duration:.2f} us",
            f"gamma_L={gamma_left:.3f}, gamma_R={gamma_right:.3f}",
            f"xi_L={1/gamma_left:.1f}, xi_R={1/abs(gamma_right):.1f} cells",
            f"pre-screened seed: {PREFERRED_SEED}",
            f"conditioned-balanced pass fraction: {np.mean(balanced_seed_success):.0%}",
            f"true i.i.d. pass fraction: {np.mean(iid_seed_success):.0%}",
            "",
            "Required controls:",
            "clean-clean / subcritical W / shifted interface / multiple seeds",
            "Timing scan is a recurrence surrogate; ramps, loss and dispersion",
            "still require measured DTL S-parameter and driver models.",
        ]
    )
    ax_text.axis("off")
    ax_text.text(
        0.02,
        0.98,
        summary_text,
        va="top",
        ha="left",
        fontsize=10,
        family="monospace",
        linespacing=1.35,
    )

    figure.suptitle(
        "Binary-disordered temporal topology: DTL experiment co-design",
        fontsize=15,
    )
    figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.965))
    figure_path = sim.result_path("dtl", "dtl_binary_experiment_feasibility.png")
    figure.savefig(figure_path, dpi=220)
    plt.close(figure)

    data_path = sim.result_path("dtl", "dtl_binary_experiment_feasibility.npz")
    np.savez_compressed(
        data_path,
        W_grid=W_grid,
        same_parent_xi=same_parent_xi,
        optimized_xi=optimized_xi,
        preferred_cell_coordinate=preferred["cell_coordinate"],
        preferred_cell_density=preferred["cell_density"],
        clean_control_cell_coordinate=clean_control["cell_coordinate"],
        clean_control_cell_density=clean_control["cell_density"],
        paper_case_cell_coordinate=paper_case["cell_coordinate"],
        paper_case_cell_density=paper_case["cell_density"],
        enhanced_case_cell_coordinate=enhanced_case["cell_coordinate"],
        enhanced_case_cell_density=enhanced_case["cell_density"],
        balanced_seed_metrics=balanced_seed_metrics,
        balanced_seed_success=balanced_seed_success,
        iid_seed_metrics=iid_seed_metrics,
        iid_seed_success=iid_seed_success,
        timing_sigma=sigma_values,
        timing_samples=timing_samples,
        timing_quantiles=timing_quantiles,
        plateau_indices=plateau_indices,
        plateau_durations=plateau_durations,
    )

    summary = {
        "paper_calibrated_range": {
            "epsilon_min": PAPER_EPSILON_MIN,
            "epsilon_max": PAPER_EPSILON_MAX,
            "binary_W": paper_w,
            "same_parent_balanced_xi_cells": paper_design[
                "localization_length"
            ],
        },
        "preferred_design": {
            "W": PREFERRED_W,
            "right_parent_ratio": PREFERRED_RIGHT_RATIO,
            "left_reference_ratio": PREFERRED_LEFT_RATIO,
            "left_cells": PREFERRED_LEFT_CELLS,
            "right_cells": PREFERRED_RIGHT_CELLS,
            "random_seed": PREFERRED_SEED,
            "n_states": plateau_indices.tolist(),
            "epsilon_states": (plateau_indices**2).tolist(),
            "plateau_durations_ns": (1e9 * plateau_durations).tolist(),
            "programmed_duration_us": 1e6 * total_duration,
            "gamma_left": gamma_left,
            "gamma_right": gamma_right,
            "xi_left_cells": 1.0 / gamma_left,
            "xi_right_cells": 1.0 / abs(gamma_right),
            "near_zero_eigenvalues": preferred["analysis"][
                "near_zero_eigenvalues"
            ].tolist(),
            "interface_weight": preferred["analysis"]["interface_weight"],
            "ipr": preferred["analysis"]["ipr"],
            "sequence_ensemble": "conditioned-balanced binary order",
            "conditioned_balanced_seed_pass_fraction": float(
                np.mean(balanced_seed_success)
            ),
            "iid_seed_pass_fraction": float(np.mean(iid_seed_success)),
        },
        "timing_surrogate": {
            "sigma_values": sigma_values.tolist(),
            "median_interface_weight": timing_quantiles[1, :, 0].tolist(),
            "median_relative_chiral_error": timing_quantiles[1, :, 3].tolist(),
        },
        "limitations": [
            "No measured voltage-to-index calibration outside the paper range.",
            "Finite ramp, driver/filter transfer function, loss, and dispersion are not yet modeled.",
            "The timing scan is a recurrence-level tolerance surrogate, not a circuit simulation.",
        ],
    }
    summary_path = sim.result_path("dtl", "dtl_binary_experiment_feasibility.json")
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print(f"paper-range W = {paper_w:.6f}")
    print(
        "paper-range same-parent xi = "
        f"{paper_design['localization_length']:.2f} cells"
    )
    print(
        f"preferred gamma = ({gamma_left:.6f}, {gamma_right:.6f}), "
        f"xi = ({1/gamma_left:.2f}, {1/abs(gamma_right):.2f}) cells"
    )
    print(
        "preferred near-zero pair = "
        f"{preferred['analysis']['near_zero_eigenvalues']}"
    )
    print(
        f"preferred interface weight = {preferred['analysis']['interface_weight']:.3f}, "
        f"IPR = {preferred['analysis']['ipr']:.3f}"
    )
    print(
        "conditioned-balanced / i.i.d. seed-screen pass fractions = "
        f"{np.mean(balanced_seed_success):.3f} / {np.mean(iid_seed_success):.3f}"
    )
    print(f"saved {figure_path}")
    print(f"saved {data_path}")
    print(f"saved {summary_path}")


if __name__ == "__main__":
    main()
