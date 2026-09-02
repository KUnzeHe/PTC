"""Plot clean bands and disorder-resolved spectra for the chiral PTC model.

True Bloch bands exist only in the clean, translation-invariant limit.  For
the random model this script therefore shows two complementary objects:

1. primitive-momentum unfolded spectral weight of a periodically repeated
   random supercell (explicitly labelled as a periodic approximant), and
2. the open-boundary spectrum versus disorder strength, which does not assume
   translation symmetry.

Run from the project root with

    python "04-仿真/02-实际数值仿真/02-无序能谱与态/disordered_ptc_band_spectrum.py"
"""

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/ptc-matplotlib")

SIMULATION_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SIMULATION_DIR))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import ptc_sim as sim


# The clean parent is slightly trivial in the convention used throughout the
# project: n_1 < n_2 gives v > w and clean winding zero.
N_1_0 = 2.0
N_2_0 = 2.1
T_BAR = 1e-15

RANDOM_SEED = 20260830
SUPERCELL_CELLS = 40
SCAN_BASE_SEED = 20260814
OPEN_CHAIN_CELLS = 101
OPEN_SAMPLE_INDEX = 9
NUM_Q = 181
W_VALUES = np.linspace(0.0, 0.85, 121)
REPRESENTATIVE_W = (0.30, 0.71)
SPECTRAL_ENERGY = np.linspace(-1.03, 1.03, 501)
SPECTRAL_BROADENING = 0.012

OUTPUT_STEM = "disordered_ptc_band_spectrum"
OUTPUT_FIGURE = sim.result_path("disordered_spectrum", f"{OUTPUT_STEM}.png")
OUTPUT_DATA = sim.result_path("disordered_spectrum", f"{OUTPUT_STEM}.npz")
OUTPUT_METADATA = sim.result_path("disordered_spectrum", f"{OUTPUT_STEM}.json")


def periodized_couplings(n_1, n_2):
    """Return exact effective bonds for one periodically closed PTC sample."""
    n_1 = np.asarray(n_1, dtype=float)
    n_2 = np.asarray(n_2, dtype=float)
    if n_1.ndim != 1 or n_2.shape != n_1.shape:
        raise ValueError("Periodic n_1 and n_2 arrays must have equal 1D shape.")
    if n_1.size < 2 or np.any(n_1 <= 0.0) or np.any(n_2 <= 0.0):
        raise ValueError("Periodic samples need at least two positive-index cells.")

    r_1 = 1.0 / n_1
    r_2 = 1.0 / n_2
    r_2_next = np.roll(r_2, -1)
    s_A = r_2 + r_1
    s_B = r_1 + r_2_next
    v = r_1 / np.sqrt(s_A * s_B)
    w = r_2_next / np.sqrt(s_B * np.roll(s_A, -1))
    return v, w


def supercell_hamiltonian(q, v, w):
    """Build a 2N-site random-supercell Bloch Hamiltonian."""
    v = np.asarray(v, dtype=float)
    w = np.asarray(w, dtype=float)
    if v.shape != w.shape or v.ndim != 1:
        raise ValueError("v and w must be equal-length one-dimensional arrays.")

    num_cells = v.size
    hamiltonian = np.zeros((2 * num_cells, 2 * num_cells), dtype=complex)
    for cell in range(num_cells):
        A = 2 * cell
        B = A + 1
        hamiltonian[A, B] = v[cell]
        hamiltonian[B, A] = v[cell]
        next_A = (A + 2) % (2 * num_cells)
        phase = np.exp(1j * q) if cell == num_cells - 1 else 1.0
        hamiltonian[B, next_A] = w[cell] * phase
        hamiltonian[next_A, B] = w[cell] * np.conjugate(phase)
    return hamiltonian


def supercell_winding(v, w, q_values):
    """Calculate the absolute winding of det Q(q) for the chiral supercell."""
    num_cells = v.size
    log_v_product = float(np.sum(np.log(v)))
    log_w_product = float(np.sum(np.log(w)))
    log_scale = max(log_v_product, log_w_product)
    v_product = np.exp(log_v_product - log_scale)
    w_product = np.exp(log_w_product - log_scale)
    permutation_sign = -1.0 if num_cells % 2 == 0 else 1.0
    determinant = (
        v_product
        + permutation_sign * w_product * np.exp(-1j * q_values)
    )
    phases = determinant / np.abs(determinant)
    increments = np.angle(phases[1:] / phases[:-1])
    return int(abs(round(np.sum(increments) / (2.0 * np.pi))))


def periodic_sample(delta, W):
    """Map one fixed random pattern to its periodically repeated supercell."""
    n_1 = np.full(delta.size, N_1_0, dtype=float)
    n_2 = N_2_0 * (1.0 + W * delta)
    return periodized_couplings(n_1, n_2)


def calculate_unfolded_spectrum(delta, W, q_values):
    """Return primitive-momentum spectral weight of a random supercell."""
    v, w = periodic_sample(delta, W)
    eigenvalues, eigenvectors = np.linalg.eigh(supercell_hamiltonian(0.0, v, w))
    num_cells = v.size
    primitive_q = np.linspace(-np.pi, np.pi, num_cells, endpoint=False)
    cell = np.arange(num_cells)
    fourier = np.exp(-1j * np.outer(primitive_q, cell)) / np.sqrt(num_cells)
    A_amplitude = fourier @ eigenvectors[0::2]
    B_amplitude = fourier @ eigenvectors[1::2]
    momentum_weight = np.abs(A_amplitude) ** 2 + np.abs(B_amplitude) ** 2

    energy_offset = (
        SPECTRAL_ENERGY[:, np.newaxis] - eigenvalues[np.newaxis, :]
    )
    broadening_kernel = np.exp(
        -0.5 * (energy_offset / SPECTRAL_BROADENING) ** 2
    )
    spectral_weight = momentum_weight @ broadening_kernel.T
    intensity_scale = np.percentile(spectral_weight, 99.5)
    if intensity_scale <= 0.0:
        raise AssertionError("The unfolded spectral weight vanished.")
    spectral_weight = np.clip(spectral_weight / intensity_scale, 0.0, 1.0)

    gamma = float(np.mean(np.log(v / w)))
    winding = supercell_winding(v, w, q_values)
    expected_winding = int(gamma < 0.0)
    if winding != expected_winding:
        raise AssertionError("Supercell winding disagrees with the bond-product criterion.")
    return primitive_q, spectral_weight, gamma, winding


def open_spectrum(delta, W_values):
    """Calculate the finite random-chain spectrum without imposing periodicity."""
    num_cells = delta.size - 1
    spectra = np.empty((W_values.size, 2 * num_cells), dtype=float)
    gamma_values = np.empty(W_values.size, dtype=float)
    edge_weights = np.empty_like(spectra)
    edge_cells = max(4, num_cells // 20)

    for W_index, W in enumerate(W_values):
        n_1, n_2, _, _ = sim.uniform_external_layers(
            num_cells=num_cells,
            n_1_0=N_1_0,
            n_2_0=N_2_0,
            W=float(W),
            delta=delta,
            t_bar=T_BAR,
        )
        mapping = sim.build_generalized_problem(n_1, n_2)
        eigenvalues, eigenvectors = np.linalg.eigh(mapping["H_eff"])
        spectra[W_index] = eigenvalues
        gamma_values[W_index] = sim.gamma_N(mapping["v"][:-1], mapping["w"])
        density = np.abs(eigenvectors) ** 2
        edge_weights[W_index] = (
            np.sum(density[: 2 * edge_cells], axis=0)
            + np.sum(density[-2 * edge_cells :], axis=0)
        )

    sign_changes = np.flatnonzero(
        np.signbit(gamma_values[1:]) != np.signbit(gamma_values[:-1])
    )
    if sign_changes.size != 1:
        raise AssertionError("The selected sample must have one gamma sign change.")
    left = int(sign_changes[0])
    crossing = W_values[left] - gamma_values[left] * (
        W_values[left + 1] - W_values[left]
    ) / (gamma_values[left + 1] - gamma_values[left])
    return {
        "spectra": spectra,
        "gamma": gamma_values,
        "edge_weights": edge_weights,
        "edge_cells": edge_cells,
        "crossing": float(crossing),
    }


def plot_results(q_values, clean_bands, supercell_results, open_results):
    """Save the clean-band / random-spectrum four-panel figure."""
    figure, axes = plt.subplots(2, 2, figsize=(11.0, 8.0))

    axes[0, 0].plot(q_values, clean_bands[0], color="tab:blue", linewidth=2.0)
    axes[0, 0].plot(q_values, clean_bands[1], color="tab:blue", linewidth=2.0)
    axes[0, 0].fill_between(
        q_values,
        clean_bands[0],
        clean_bands[1],
        color="tab:blue",
        alpha=0.08,
    )
    axes[0, 0].axhline(0.0, color="0.55", linewidth=0.8)
    axes[0, 0].set_title(r"(a) Clean Bloch bands: $W=0$, $\nu=0$")
    axes[0, 0].set_ylabel(r"Mapped eigenvalue $\lambda$")

    random_axes = [axes[0, 1], axes[1, 0]]
    for axis, W, result, panel in zip(
        random_axes,
        REPRESENTATIVE_W,
        supercell_results,
        ("b", "c"),
    ):
        primitive_q, spectral_weight, gamma, winding = result
        axis.pcolormesh(
            primitive_q,
            SPECTRAL_ENERGY,
            spectral_weight.T,
            shading="auto",
            cmap="magma",
            vmin=0.0,
            vmax=1.0,
            rasterized=True,
        )
        axis.axhline(0.0, color="tab:red", linewidth=0.8, alpha=0.8)
        axis.set_title(
            rf"({panel}) Unfolded random supercell: $W={W:.2f}$, "
            rf"$\nu_{{\rm SC}}={winding}$"
        )
        axis.text(
            0.03,
            0.05,
            rf"$\gamma_{{\rm SC}}={gamma:+.3f}$",
            transform=axis.transAxes,
            fontsize=9,
            bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "0.8"},
        )
        axis.set_ylabel(r"Mapped eigenvalue $\lambda$")

    spectrum_axis = axes[1, 1]
    midgap_limit = 0.09
    W_mesh = np.broadcast_to(
        W_VALUES[:, np.newaxis], open_results["spectra"].shape
    )
    midgap_mask = np.abs(open_results["spectra"]) <= midgap_limit
    plotted_W = W_mesh[midgap_mask]
    plotted_eigenvalues = open_results["spectra"][midgap_mask]
    plotted_edge_weights = open_results["edge_weights"][midgap_mask]
    draw_order = np.argsort(plotted_edge_weights)
    plotted_W = plotted_W[draw_order]
    plotted_eigenvalues = plotted_eigenvalues[draw_order]
    plotted_edge_weights = plotted_edge_weights[draw_order]
    color_max = float(np.percentile(plotted_edge_weights, 99.5))
    color_norm = matplotlib.colors.Normalize(vmin=0.0, vmax=color_max)
    highlighted = spectrum_axis.scatter(
        plotted_W,
        plotted_eigenvalues,
        c=plotted_edge_weights,
        s=8,
        cmap="viridis",
        norm=color_norm,
        edgecolors="none",
        alpha=0.9,
        rasterized=True,
    )
    spectrum_axis.axhline(0.0, color="black", linewidth=0.8)
    spectrum_axis.axvline(
        open_results["crossing"],
        color="tab:red",
        linestyle="--",
        linewidth=1.2,
        label=rf"$\gamma_N=0$: $W\approx{open_results['crossing']:.3f}$",
    )
    spectrum_axis.set_ylim(-midgap_limit, midgap_limit)
    spectrum_axis.set_title("(d) All open-boundary mid-gap states")
    spectrum_axis.set_ylabel(r"Mapped eigenvalue $\lambda$")
    spectrum_axis.legend(loc="upper right", fontsize=8)
    colorbar = figure.colorbar(highlighted, ax=spectrum_axis, pad=0.02)
    colorbar.set_label(
        rf"Weight in first/last {open_results['edge_cells']} cells"
    )

    for axis in axes.ravel():
        axis.set_xlabel(r"$q$" if axis is not spectrum_axis else r"Disorder strength $W$")
        axis.grid(alpha=0.18)
    for axis in (axes[0, 0], axes[0, 1], axes[1, 0]):
        axis.set_xlim(-np.pi, np.pi)
        axis.set_xticks([-np.pi, 0.0, np.pi])
        axis.set_xticklabels([r"$-\pi$", "0", r"$\pi$"])
        axis.set_ylim(-1.03, 1.03)

    figure.suptitle(
        "Chiral PTC: clean Bloch bands and disorder-resolved spectra",
        fontsize=13,
    )
    figure.tight_layout()
    figure.savefig(OUTPUT_FIGURE, dpi=220)
    plt.close(figure)


def save_outputs(q_values, clean_bands, supercell_results, open_results):
    """Save plotted arrays and a compact provenance record."""
    np.savez_compressed(
        OUTPUT_DATA,
        q_values=q_values,
        clean_lower=clean_bands[0],
        clean_upper=clean_bands[1],
        representative_W=np.asarray(REPRESENTATIVE_W),
        supercell_primitive_q=supercell_results[0][0],
        spectral_energy=SPECTRAL_ENERGY,
        supercell_spectral_weight=np.stack(
            [item[1] for item in supercell_results]
        ),
        supercell_gamma=np.asarray([item[2] for item in supercell_results]),
        supercell_winding=np.asarray([item[3] for item in supercell_results]),
        W_values=W_VALUES,
        **open_results,
    )
    metadata = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": "uniform random external layers with tau_j/n_j=t_bar",
        "clean_parent": {"n_1_0": N_1_0, "n_2_0": N_2_0, "t_bar_s": T_BAR},
        "random_seed": RANDOM_SEED,
        "supercell_cells": SUPERCELL_CELLS,
        "open_chain_cells": OPEN_CHAIN_CELLS,
        "open_chain_sample": {
            "scan_base_seed": SCAN_BASE_SEED,
            "sample_index": OPEN_SAMPLE_INDEX,
            "recipe": "SeedSequence([scan_base_seed, open_chain_cells - 1, sample_index])",
            "selection_note": "Existing N=100 scan sample; shown only as a representative spectrum, not ensemble evidence.",
        },
        "representative_W": list(REPRESENTATIVE_W),
        "interpretation": {
            "panel_a": "true clean Bloch bands",
            "panels_b_c": "primitive-momentum unfolded spectral weight of one periodically repeated random supercell",
            "panel_d": "all finite open-chain mid-gap eigenstates colored by their total weight in the first and last 5% of cells; no Bloch assumption and no preselection by proximity to zero",
        },
        "outputs": {"figure": OUTPUT_FIGURE.name, "data": OUTPUT_DATA.name},
    }
    OUTPUT_METADATA.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def main():
    q_values = np.linspace(-np.pi, np.pi, NUM_Q)
    v_clean, w_clean = sim.ssh_couplings(N_1_0, N_2_0)
    clean_bands = sim.ssh_bands(q_values, v_clean, w_clean)

    rng = np.random.default_rng(RANDOM_SEED)
    supercell_delta = rng.uniform(-1.0, 1.0, SUPERCELL_CELLS)
    open_seed = np.random.SeedSequence(
        [SCAN_BASE_SEED, OPEN_CHAIN_CELLS - 1, OPEN_SAMPLE_INDEX]
    )
    open_rng = np.random.default_rng(open_seed)
    open_delta = open_rng.uniform(-1.0, 1.0, OPEN_CHAIN_CELLS + 1)
    supercell_results = [
        calculate_unfolded_spectrum(supercell_delta, W, q_values)
        for W in REPRESENTATIVE_W
    ]
    open_results = open_spectrum(open_delta, W_VALUES)

    if not supercell_results[0][2] > 0.0:
        raise AssertionError("The lower-W representative is not trivial.")
    if not supercell_results[1][2] < 0.0:
        raise AssertionError("The higher-W representative is not topological.")

    plot_results(q_values, clean_bands, supercell_results, open_results)
    save_outputs(q_values, clean_bands, supercell_results, open_results)

    print("PTC band/spectrum figure completed.")
    for W, (_, _, gamma, winding) in zip(REPRESENTATIVE_W, supercell_results):
        print(f"  W={W:.2f}: gamma_SC={gamma:+.6f}, nu_SC={winding}")
    print(f"  Open-chain gamma crossing: W={open_results['crossing']:.6f}")
    print(f"Figure: {OUTPUT_FIGURE.resolve()}")
    print(f"Data: {OUTPUT_DATA.resolve()}")
    print(f"Metadata: {OUTPUT_METADATA.resolve()}")


if __name__ == "__main__":
    main()
