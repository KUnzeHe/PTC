"""Effective finite-cell ladder model for the Xiong DTL platform.

The supplementary paper reports the distributed host inductance/capacitance,
the loaded series inductance, and a long-wave Bloch impedance, but it does not
fully identify the varactor C(V, f), parasitics, or every bias-network state.
This module therefore implements a deliberately transparent effective model:

    L_cell = L_0 a + L_load,
    C_cell(t) = epsilon_0 epsilon_eff(t) a.

Charge on the shunt capacitors and current through the series inductors are the
states.  Charge continuity is consequently enforced automatically at temporal
capacitance jumps.  The model is suitable for finite-cell dispersion, terminal
leakage, and first-pass loss budgets; it is not a component-resolved SPICE
replacement.
"""

import numpy as np

from .constants import C_0, EPSILON_0, MU_0


def _positive_finite(name, value):
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be positive and finite.")
    return float(value)


def _nonnegative_finite(name, value):
    if not np.isfinite(value) or value < 0.0:
        raise ValueError(f"{name} must be non-negative and finite.")
    return float(value)


def infer_effective_cell_geometry(
    distributed_inductance,
    loaded_inductance,
    epsilon_eff_reference,
    bloch_impedance,
    epsilon_0=EPSILON_0,
    mu_0=MU_0,
):
    """Infer the cell length from the reported long-wave impedance.

    The inference solves

    ``Z_ref^2 = (L_0 a + L_load)/(epsilon_0 epsilon_ref a)``.

    It is an internally testable reconstruction, not a paper-reported cell
    length.  A non-positive denominator means the supplied measurements cannot
    be represented by this effective ladder.
    """
    distributed_inductance = _positive_finite(
        "distributed_inductance", distributed_inductance
    )
    loaded_inductance = _positive_finite(
        "loaded_inductance", loaded_inductance
    )
    epsilon_eff_reference = _positive_finite(
        "epsilon_eff_reference", epsilon_eff_reference
    )
    bloch_impedance = _positive_finite(
        "bloch_impedance", bloch_impedance
    )
    epsilon_0 = _positive_finite("epsilon_0", epsilon_0)
    mu_0 = _positive_finite("mu_0", mu_0)

    denominator = (
        bloch_impedance**2 * epsilon_0 * epsilon_eff_reference
        - distributed_inductance
    )
    if denominator <= 0.0:
        raise ValueError(
            "Reported parameters do not imply a positive effective cell length."
        )
    cell_length = loaded_inductance / denominator
    cell_inductance = (
        distributed_inductance * cell_length + loaded_inductance
    )
    cell_capacitance = (
        epsilon_0 * epsilon_eff_reference * cell_length
    )
    effective_permeability = cell_inductance / cell_length
    relative_permeability = effective_permeability / mu_0
    phase_index = np.sqrt(relative_permeability * epsilon_eff_reference)
    return {
        "cell_length": float(cell_length),
        "cell_inductance": float(cell_inductance),
        "cell_capacitance_reference": float(cell_capacitance),
        "reconstructed_impedance": float(
            np.sqrt(cell_inductance / cell_capacitance)
        ),
        "effective_permeability": float(effective_permeability),
        "relative_permeability": float(relative_permeability),
        "phase_index_reference": float(phase_index),
    }


def effective_cell_capacitance(
    epsilon_eff, cell_length, epsilon_0=EPSILON_0
):
    """Map calibrated effective relative permittivity to shunt capacitance."""
    epsilon_eff = np.asarray(epsilon_eff, dtype=float)
    if epsilon_eff.size == 0 or not np.all(np.isfinite(epsilon_eff)):
        raise ValueError("epsilon_eff must contain finite values.")
    if np.any(epsilon_eff <= 0.0):
        raise ValueError("epsilon_eff must be positive.")
    cell_length = _positive_finite("cell_length", cell_length)
    epsilon_0 = _positive_finite("epsilon_0", epsilon_0)
    capacitance = epsilon_0 * epsilon_eff * cell_length
    if capacitance.ndim == 0:
        return float(capacitance)
    return capacitance


def open_ladder_mode_frequencies(num_cells, cell_inductance, cell_capacitance):
    """Return the lossless open-chain normal-mode frequencies in hertz.

    Mode zero is the static common-voltage mode.  Modes ``1..N-1`` obey

    ``omega_m = 2/sqrt(LC) sin(m pi/(2N))``.
    """
    if not isinstance(num_cells, int) or num_cells < 2:
        raise ValueError("num_cells must be an integer of at least two.")
    cell_inductance = _positive_finite(
        "cell_inductance", cell_inductance
    )
    cell_capacitance = _positive_finite(
        "cell_capacitance", cell_capacitance
    )
    mode_number = np.arange(num_cells, dtype=float)
    angular_frequency = (
        2.0
        / np.sqrt(cell_inductance * cell_capacitance)
        * np.sin(mode_number * np.pi / (2.0 * num_cells))
    )
    return angular_frequency / (2.0 * np.pi)


def nearest_open_ladder_mode(
    num_cells, cell_inductance, cell_capacitance, target_frequency
):
    """Return the non-static open-chain mode nearest a target frequency."""
    target_frequency = _positive_finite(
        "target_frequency", target_frequency
    )
    frequencies = open_ladder_mode_frequencies(
        num_cells, cell_inductance, cell_capacitance
    )
    mode_number = int(
        1 + np.argmin(np.abs(frequencies[1:] - target_frequency))
    )
    return {
        "mode_number": mode_number,
        "frequency": float(frequencies[mode_number]),
        "relative_detuning": float(
            (frequencies[mode_number] - target_frequency) / target_frequency
        ),
    }


def _termination_conductance(name, resistance):
    if np.isinf(resistance):
        return 0.0
    resistance = _positive_finite(name, resistance)
    return 1.0 / resistance


def ladder_state_matrix(
    num_cells,
    cell_inductance,
    cell_capacitance,
    series_resistance=0.0,
    shunt_conductance=0.0,
    left_termination=np.inf,
    right_termination=np.inf,
):
    """Build the static state matrix for states ``(q_0..q_N-1, i_0..i_N-2)``."""
    if not isinstance(num_cells, int) or num_cells < 2:
        raise ValueError("num_cells must be an integer of at least two.")
    cell_inductance = _positive_finite(
        "cell_inductance", cell_inductance
    )
    series_resistance = _nonnegative_finite(
        "series_resistance", series_resistance
    )
    shunt_conductance = _nonnegative_finite(
        "shunt_conductance", shunt_conductance
    )
    capacitance = np.asarray(cell_capacitance, dtype=float)
    if capacitance.ndim == 0:
        capacitance = np.full(num_cells, float(capacitance))
    if capacitance.shape != (num_cells,):
        raise ValueError("cell_capacitance must be scalar or length num_cells.")
    if not np.all(np.isfinite(capacitance)) or np.any(capacitance <= 0.0):
        raise ValueError("cell_capacitance must be positive and finite.")

    incidence = np.zeros((num_cells, num_cells - 1), dtype=float)
    branch = np.arange(num_cells - 1)
    incidence[branch, branch] = 1.0
    incidence[branch + 1, branch] = -1.0

    conductance = np.full(num_cells, shunt_conductance, dtype=float)
    conductance[0] += _termination_conductance(
        "left_termination", left_termination
    )
    conductance[-1] += _termination_conductance(
        "right_termination", right_termination
    )
    inverse_capacitance = 1.0 / capacitance
    qq_block = -np.diag(conductance * inverse_capacitance)
    qi_block = -incidence
    iq_block = (
        incidence.T * inverse_capacitance[np.newaxis, :]
    ) / cell_inductance
    ii_block = -(
        series_resistance / cell_inductance
    ) * np.eye(num_cells - 1)
    return np.block([[qq_block, qi_block], [iq_block, ii_block]])


def ladder_modal_pole(
    num_cells,
    cell_inductance,
    cell_capacitance,
    target_frequency,
    series_resistance=0.0,
    shunt_conductance=0.0,
    left_termination=np.inf,
    right_termination=np.inf,
):
    """Return the damped ladder pole closest to a positive target frequency."""
    target_frequency = _positive_finite(
        "target_frequency", target_frequency
    )
    matrix = ladder_state_matrix(
        num_cells=num_cells,
        cell_inductance=cell_inductance,
        cell_capacitance=cell_capacitance,
        series_resistance=series_resistance,
        shunt_conductance=shunt_conductance,
        left_termination=left_termination,
        right_termination=right_termination,
    )
    poles = np.linalg.eigvals(matrix)
    positive = poles[np.imag(poles) > 0.0]
    if positive.size == 0:
        raise ValueError("No oscillatory ladder pole was found.")
    pole = positive[
        np.argmin(np.abs(np.imag(positive) / (2.0 * np.pi) - target_frequency))
    ]
    decay_rate = max(0.0, float(-np.real(pole)))
    amplitude_time_constant = (
        float("inf") if decay_rate == 0.0 else 1.0 / decay_rate
    )
    energy_time_constant = (
        float("inf") if decay_rate == 0.0 else 0.5 / decay_rate
    )
    quality_factor = (
        float("inf")
        if decay_rate == 0.0
        else float(abs(np.imag(pole)) / (2.0 * decay_rate))
    )
    return {
        "pole": complex(pole),
        "frequency": float(np.imag(pole) / (2.0 * np.pi)),
        "amplitude_decay_rate": decay_rate,
        "amplitude_time_constant": amplitude_time_constant,
        "energy_time_constant": energy_time_constant,
        "quality_factor": quality_factor,
    }


def open_ladder_mode_state(
    num_cells,
    mode_number,
    cell_capacitance,
    voltage_amplitude=1.0,
):
    """Initialize an open-chain standing mode at maximum electric energy."""
    if not isinstance(num_cells, int) or num_cells < 2:
        raise ValueError("num_cells must be an integer of at least two.")
    if (
        not isinstance(mode_number, int)
        or not 1 <= mode_number < num_cells
    ):
        raise ValueError("mode_number must lie between one and num_cells - 1.")
    cell_capacitance = _positive_finite(
        "cell_capacitance", cell_capacitance
    )
    voltage_amplitude = _positive_finite(
        "voltage_amplitude", voltage_amplitude
    )
    node = np.arange(num_cells, dtype=float)
    voltage = voltage_amplitude * np.cos(
        mode_number * np.pi * (node + 0.5) / num_cells
    )
    charge = cell_capacitance * voltage
    current = np.zeros(num_cells - 1, dtype=float)
    return np.concatenate((charge, current))


def open_ladder_traveling_state(
    num_cells,
    mode_number,
    cell_inductance,
    cell_capacitance,
    voltage_amplitude=1.0,
):
    """Return the positive-frequency analytic state of an open ladder mode.

    A real standing-mode voltage at maximum electric energy contains equal
    positive- and negative-frequency components.  Temporal-interface response
    is phase sensitive, so virtual experiments should normally use this
    complex analytic eigenstate and take its real part only when synthesizing a
    physical carrier waveform.
    """
    if not isinstance(num_cells, int) or num_cells < 2:
        raise ValueError("num_cells must be an integer of at least two.")
    if (
        not isinstance(mode_number, int)
        or not 1 <= mode_number < num_cells
    ):
        raise ValueError("mode_number must lie between one and num_cells - 1.")
    cell_inductance = _positive_finite(
        "cell_inductance", cell_inductance
    )
    cell_capacitance = _positive_finite(
        "cell_capacitance", cell_capacitance
    )
    voltage_amplitude = _positive_finite(
        "voltage_amplitude", voltage_amplitude
    )
    matrix = ladder_state_matrix(
        num_cells=num_cells,
        cell_inductance=cell_inductance,
        cell_capacitance=cell_capacitance,
    )
    poles, eigenvectors = np.linalg.eig(matrix)
    positive_indices = np.flatnonzero(np.imag(poles) > 0.0)
    ordered = positive_indices[
        np.argsort(np.imag(poles[positive_indices]))
    ]
    selected = int(ordered[mode_number - 1])
    state = eigenvectors[:, selected]
    voltage = state[:num_cells] / cell_capacitance
    state = state * (voltage_amplitude / np.max(np.abs(voltage)))
    return {
        "state": state,
        "pole": complex(poles[selected]),
        "frequency": float(np.imag(poles[selected]) / (2.0 * np.pi)),
    }


def ladder_energy(state, num_cells, cell_inductance, cell_capacitance):
    """Return total electric plus magnetic energy for one or many states."""
    if not isinstance(num_cells, int) or num_cells < 2:
        raise ValueError("num_cells must be an integer of at least two.")
    cell_inductance = _positive_finite(
        "cell_inductance", cell_inductance
    )
    state = np.asarray(state)
    if state.shape[-1] != 2 * num_cells - 1:
        raise ValueError("state has the wrong final dimension.")
    capacitance = np.asarray(cell_capacitance, dtype=float)
    if capacitance.ndim == 0:
        capacitance = np.full(num_cells, float(capacitance))
    if capacitance.shape != (num_cells,):
        raise ValueError("cell_capacitance must be scalar or length num_cells.")
    if not np.all(np.isfinite(capacitance)) or np.any(capacitance <= 0.0):
        raise ValueError("cell_capacitance must be positive and finite.")
    charge = state[..., :num_cells]
    current = state[..., num_cells:]
    electric = np.sum(np.abs(charge) ** 2 / (2.0 * capacitance), axis=-1)
    magnetic = 0.5 * cell_inductance * np.sum(
        np.abs(current) ** 2, axis=-1
    )
    return electric + magnetic


def _ladder_rhs(
    state,
    num_cells,
    cell_inductance,
    capacitance,
    series_resistance,
    shunt_conductance,
    left_conductance,
    right_conductance,
):
    charge = state[:num_cells]
    current = state[num_cells:]
    voltage = charge / capacitance
    charge_rate = -shunt_conductance * voltage
    charge_rate = np.array(charge_rate, copy=True)
    charge_rate[:-1] -= current
    charge_rate[1:] += current
    charge_rate[0] -= left_conductance * voltage[0]
    charge_rate[-1] -= right_conductance * voltage[-1]
    current_rate = (
        voltage[:-1]
        - voltage[1:]
        - series_resistance * current
    ) / cell_inductance
    return np.concatenate((charge_rate, current_rate))


def simulate_piecewise_uniform_ladder(
    time_edges,
    capacitance_segments,
    initial_state,
    num_cells,
    cell_inductance,
    series_resistance=0.0,
    shunt_conductance=0.0,
    left_termination=np.inf,
    right_termination=np.inf,
    maximum_step=25e-12,
):
    """Integrate a spatially uniform, piecewise-time-varying finite ladder.

    A fourth-order Runge--Kutta step is used within each constant-capacitance
    segment.  The charge/current state is copied unchanged across temporal
    jumps, which is the correct lumped-circuit continuity rule.  Returned
    energies use the capacitance immediately after each internal jump.
    """
    if not isinstance(num_cells, int) or num_cells < 2:
        raise ValueError("num_cells must be an integer of at least two.")
    cell_inductance = _positive_finite(
        "cell_inductance", cell_inductance
    )
    series_resistance = _nonnegative_finite(
        "series_resistance", series_resistance
    )
    shunt_conductance = _nonnegative_finite(
        "shunt_conductance", shunt_conductance
    )
    maximum_step = _positive_finite("maximum_step", maximum_step)
    left_conductance = _termination_conductance(
        "left_termination", left_termination
    )
    right_conductance = _termination_conductance(
        "right_termination", right_termination
    )

    time_edges = np.asarray(time_edges, dtype=float)
    capacitance_segments = np.asarray(capacitance_segments, dtype=float)
    if time_edges.ndim != 1 or time_edges.size < 2:
        raise ValueError("time_edges must be a one-dimensional edge array.")
    if not np.all(np.isfinite(time_edges)) or np.any(np.diff(time_edges) <= 0.0):
        raise ValueError("time_edges must be finite and strictly increasing.")
    num_segments = time_edges.size - 1
    if capacitance_segments.ndim == 1:
        if capacitance_segments.shape != (num_segments,):
            raise ValueError(
                "capacitance_segments must have one value per time segment."
            )
        capacitance_segments = np.repeat(
            capacitance_segments[:, np.newaxis], num_cells, axis=1
        )
    if capacitance_segments.shape != (num_segments, num_cells):
        raise ValueError(
            "capacitance_segments must have shape (segments, num_cells)."
        )
    if (
        not np.all(np.isfinite(capacitance_segments))
        or np.any(capacitance_segments <= 0.0)
    ):
        raise ValueError("capacitance_segments must be positive and finite.")

    state = np.asarray(initial_state)
    if state.shape != (2 * num_cells - 1,):
        raise ValueError("initial_state has the wrong shape.")
    if not np.all(np.isfinite(state)):
        raise ValueError("initial_state must contain finite values.")
    state = state.astype(np.result_type(state, float), copy=True)
    states = np.empty((time_edges.size, state.size), dtype=state.dtype)
    states[0] = state

    for segment_index, duration in enumerate(np.diff(time_edges)):
        capacitance = capacitance_segments[segment_index]
        num_steps = max(1, int(np.ceil(duration / maximum_step)))
        step = duration / num_steps
        for _ in range(num_steps):
            arguments = (
                num_cells,
                cell_inductance,
                capacitance,
                series_resistance,
                shunt_conductance,
                left_conductance,
                right_conductance,
            )
            k_1 = _ladder_rhs(state, *arguments)
            k_2 = _ladder_rhs(state + 0.5 * step * k_1, *arguments)
            k_3 = _ladder_rhs(state + 0.5 * step * k_2, *arguments)
            k_4 = _ladder_rhs(state + step * k_3, *arguments)
            state = state + step * (
                k_1 + 2.0 * k_2 + 2.0 * k_3 + k_4
            ) / 6.0
        states[segment_index + 1] = state

    edge_capacitance = np.vstack(
        (capacitance_segments, capacitance_segments[-1])
    )
    if num_segments > 1:
        edge_capacitance[1:-1] = capacitance_segments[1:]
    energies = np.array(
        [
            ladder_energy(
                states[index],
                num_cells,
                cell_inductance,
                edge_capacitance[index],
            )
            for index in range(time_edges.size)
        ]
    )
    return {
        "time": time_edges.copy(),
        "state": states,
        "energy": energies,
        "capacitance_at_edges": edge_capacitance,
    }


def guided_wavelength_count(
    num_cells, cell_length, phase_index, frequency, c_0=C_0
):
    """Return how many long-wave guided wavelengths fit in the finite DTL."""
    if not isinstance(num_cells, int) or num_cells < 1:
        raise ValueError("num_cells must be a positive integer.")
    cell_length = _positive_finite("cell_length", cell_length)
    phase_index = _positive_finite("phase_index", phase_index)
    frequency = _positive_finite("frequency", frequency)
    c_0 = _positive_finite("c_0", c_0)
    return float(num_cells * cell_length * frequency * phase_index / c_0)
