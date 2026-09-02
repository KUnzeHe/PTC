"""Reproduce the clean two-layer PTC k-gap.

Change the parameters below, then run:

    python "04-仿真/01-理论推导与数值验证/clean_ptc_k_gap.py"
"""

import sys
from pathlib import Path

SIMULATION_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SIMULATION_DIR))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import ptc_sim as sim


# Model parameters from Yang et al. Figure 1(c).
n_1 = 4.0  # Refractive index of temporal layer 1.
n_2 = 2.0  # Refractive index of temporal layer 2.
t_bar = 1e-15  # tau_j / n_j, in seconds
normalized_k_max = 5.2  # Upper bound of 2*k*c*t_bar/pi.
num_k = 2001  # Number of k samples.

output_path = sim.result_path("theory_validation", "clean_ptc_k_gap.png")


def calculate_dispersion():
    """Calculate the baseline using the shared simulation API."""
    return sim.clean_ptc_dispersion(
        n_1,
        n_2,
        t_bar,
        normalized_k_max,
        num_k,
    )


def plot_dispersion(
    normalized_k_values,
    normalized_frequency,
    cos_omega_t,
    k_gap_mask,
):
    """Plot the dispersion and the corresponding cos(Omega T)."""
    figure, (dispersion_axis, cosine_axis) = plt.subplots(
        1,
        2,
        figsize=(11, 4.5),
        sharex=True,
    )

    dispersion_axis.fill_between(
        normalized_k_values,
        -0.5,
        0.5,
        where=k_gap_mask,
        color="lightgray",
        label=r"$k$-gap",
    )
    dispersion_axis.plot(
        normalized_k_values,
        normalized_frequency,
        color="black",
        label="Allowed band",
    )
    dispersion_axis.plot(
        normalized_k_values,
        -normalized_frequency,
        color="black",
    )

    dispersion_axis.set_xlabel(r"$2kc\bar{t}/\pi$")
    dispersion_axis.set_ylabel(r"$\Omega T/(2\pi)$")
    dispersion_axis.set_xlim(0.0, normalized_k_max)
    dispersion_axis.set_ylim(-0.52, 0.52)
    dispersion_axis.set_title(
        rf"Clean PTC: $n_1={n_1:g}$, $n_2={n_2:g}$, "
        rf"$\bar{{t}}={t_bar/1e-15:g}$ fs"
    )
    dispersion_axis.legend()
    dispersion_axis.grid(alpha=0.3)

    cosine_axis.fill_between(
        normalized_k_values,
        np.min(cos_omega_t),
        np.max(cos_omega_t),
        where=k_gap_mask,
        color="lightgray",
    )
    cosine_axis.plot(normalized_k_values, cos_omega_t, color="black")
    cosine_axis.axhline(1.0, color="gray", linestyle="--")
    cosine_axis.axhline(-1.0, color="gray", linestyle="--")
    cosine_axis.set_xlabel(r"$2kc\bar{t}/\pi$")
    cosine_axis.set_ylabel(r"$\cos(\Omega T)$")
    cosine_axis.set_xlim(0.0, normalized_k_max)
    cosine_axis.set_title(r"$\cos(\Omega T)=\mathrm{Tr}(M)/2$")
    cosine_axis.grid(alpha=0.3)

    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def main():
    (
        normalized_k_values,
        normalized_frequency,
        cos_omega_t,
        k_gap_mask,
    ) = calculate_dispersion()
    plot_dispersion(
        normalized_k_values,
        normalized_frequency,
        cos_omega_t,
        k_gap_mask,
    )
    print(f"Figure: {output_path.resolve()}")


if __name__ == "__main__":
    main()
