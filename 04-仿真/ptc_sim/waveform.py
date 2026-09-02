"""Continuous-waveform and hardware-tolerance surrogates for a DTL PTC."""

import numpy as np

from .constants import C_0, ETA_0


def phase_compensated_durations(
    n_layers,
    t_bar,
    rise_time,
    quadrature_points=1001,
):
    """Adjust plateau durations so each smoothed layer keeps optical time t_bar.

    Each nominal layer receives the adjacent half-ramps.  Its flat portion is
    lengthened or shortened so the integral of ``dt / n(t)`` over that complete
    interval remains exactly ``t_bar`` to quadrature accuracy.
    """
    n_layers = np.asarray(n_layers, dtype=float)
    if n_layers.ndim != 1 or n_layers.size == 0:
        raise ValueError("n_layers must be a nonempty one-dimensional array.")
    if not np.all(np.isfinite(n_layers)) or np.any(n_layers <= 0.0):
        raise ValueError("n_layers must contain positive finite values.")
    if not np.isfinite(t_bar) or t_bar <= 0.0:
        raise ValueError("t_bar must be positive and finite.")
    if not np.isfinite(rise_time) or rise_time < 0.0:
        raise ValueError("rise_time must be non-negative and finite.")
    if not isinstance(quadrature_points, int) or quadrature_points < 101:
        raise ValueError("quadrature_points must be an integer of at least 101.")
    if quadrature_points % 2 == 0:
        quadrature_points += 1
    if rise_time == 0.0:
        return t_bar * n_layers

    half_ramp_optical_time = np.zeros(n_layers.size, dtype=float)
    ramp_padding = np.zeros(n_layers.size, dtype=float)
    coordinate = np.linspace(0.0, 1.0, quadrature_points)
    blend = 0.5 - 0.5 * np.cos(np.pi * coordinate)
    midpoint = quadrature_points // 2
    for boundary in range(n_layers.size - 1):
        ramp_index = (
            (1.0 - blend) * n_layers[boundary]
            + blend * n_layers[boundary + 1]
        )
        left_integral = rise_time * np.trapezoid(
            1.0 / ramp_index[: midpoint + 1],
            coordinate[: midpoint + 1],
        )
        right_integral = rise_time * np.trapezoid(
            1.0 / ramp_index[midpoint:],
            coordinate[midpoint:],
        )
        half_ramp_optical_time[boundary] += left_integral
        half_ramp_optical_time[boundary + 1] += right_integral
        ramp_padding[boundary] += 0.5 * rise_time
        ramp_padding[boundary + 1] += 0.5 * rise_time

    flat_duration = n_layers * (t_bar - half_ramp_optical_time)
    if np.any(flat_duration <= 0.0):
        raise ValueError("rise_time leaves no positive flat duration in a layer.")
    return flat_duration + ramp_padding


def sample_raised_cosine_waveform(
    n_layers,
    tau_layers,
    rise_time,
    samples_per_shortest_layer=24,
    samples_per_rise=10,
):
    """Discretize a multilevel waveform with raised-cosine transitions.

    The nominal layer boundaries and total duration are unchanged.  A transition
    of width ``rise_time`` is centered on each boundary and borrows half of its
    duration from each adjacent plateau.
    """
    n_layers = np.asarray(n_layers, dtype=float)
    tau_layers = np.asarray(tau_layers, dtype=float)
    if (
        n_layers.ndim != 1
        or tau_layers.ndim != 1
        or n_layers.size != tau_layers.size
        or n_layers.size == 0
    ):
        raise ValueError("n_layers and tau_layers must be equal nonempty 1D arrays.")
    if not np.all(np.isfinite(n_layers)) or np.any(n_layers <= 0.0):
        raise ValueError("n_layers must contain positive finite values.")
    if not np.all(np.isfinite(tau_layers)) or np.any(tau_layers <= 0.0):
        raise ValueError("tau_layers must contain positive finite values.")
    if not np.isfinite(rise_time) or rise_time < 0.0:
        raise ValueError("rise_time must be non-negative and finite.")
    if not isinstance(samples_per_shortest_layer, int) or samples_per_shortest_layer < 2:
        raise ValueError("samples_per_shortest_layer must be an integer >= 2.")
    if not isinstance(samples_per_rise, int) or samples_per_rise < 2:
        raise ValueError("samples_per_rise must be an integer >= 2.")
    if rise_time >= np.min(tau_layers):
        raise ValueError("rise_time must be shorter than every nominal layer.")

    boundaries = np.concatenate(([0.0], np.cumsum(tau_layers)))
    total_duration = float(boundaries[-1])
    if rise_time == 0.0:
        return {
            "time_edges": boundaries,
            "time_midpoints": 0.5 * (boundaries[:-1] + boundaries[1:]),
            "n_segments": n_layers.copy(),
            "dt_segments": tau_layers.copy(),
            "nominal_boundaries": boundaries,
        }

    target_dt = min(
        float(np.min(tau_layers)) / samples_per_shortest_layer,
        rise_time / samples_per_rise,
    )
    num_segments = int(np.ceil(total_duration / target_dt))
    time_edges = np.linspace(0.0, total_duration, num_segments + 1)
    time_midpoints = 0.5 * (time_edges[:-1] + time_edges[1:])
    dt_segments = np.diff(time_edges)
    layer_indices = np.searchsorted(
        boundaries[1:], time_midpoints, side="right"
    )
    layer_indices = np.minimum(layer_indices, n_layers.size - 1)
    n_segments = n_layers[layer_indices].copy()

    half_rise = 0.5 * rise_time
    for boundary_index, boundary_time in enumerate(boundaries[1:-1], start=1):
        mask = np.abs(time_midpoints - boundary_time) < half_rise
        if not np.any(mask):
            continue
        transition_coordinate = (
            time_midpoints[mask] - (boundary_time - half_rise)
        ) / rise_time
        blend = 0.5 - 0.5 * np.cos(np.pi * transition_coordinate)
        n_segments[mask] = (
            (1.0 - blend) * n_layers[boundary_index - 1]
            + blend * n_layers[boundary_index]
        )

    return {
        "time_edges": time_edges,
        "time_midpoints": time_midpoints,
        "n_segments": n_segments,
        "dt_segments": dt_segments,
        "nominal_boundaries": boundaries,
    }


def sample_compact_raised_cosine_waveform(
    n_layers,
    tau_layers,
    rise_time,
    samples_per_rise=12,
    samples_per_plateau=12,
):
    """Discretize only transition regions and keep plateaus as exact segments.

    This has the same centered raised-cosine convention as
    :func:`sample_raised_cosine_waveform`, but it avoids oversampling long flat
    plateaus.  It is intended for multi-seed tolerance scans where the dense
    uniform time grid would be unnecessarily expensive.
    """
    n_layers = np.asarray(n_layers, dtype=float)
    tau_layers = np.asarray(tau_layers, dtype=float)
    if (
        n_layers.ndim != 1
        or tau_layers.ndim != 1
        or n_layers.size != tau_layers.size
        or n_layers.size == 0
    ):
        raise ValueError("n_layers and tau_layers must be equal nonempty 1D arrays.")
    if not np.all(np.isfinite(n_layers)) or np.any(n_layers <= 0.0):
        raise ValueError("n_layers must contain positive finite values.")
    if not np.all(np.isfinite(tau_layers)) or np.any(tau_layers <= 0.0):
        raise ValueError("tau_layers must contain positive finite values.")
    if not np.isfinite(rise_time) or rise_time < 0.0:
        raise ValueError("rise_time must be non-negative and finite.")
    if not isinstance(samples_per_rise, int) or samples_per_rise < 2:
        raise ValueError("samples_per_rise must be an integer >= 2.")
    if not isinstance(samples_per_plateau, int) or samples_per_plateau < 1:
        raise ValueError("samples_per_plateau must be an integer >= 1.")
    if rise_time >= np.min(tau_layers):
        raise ValueError("rise_time must be shorter than every nominal layer.")

    boundaries = np.concatenate(([0.0], np.cumsum(tau_layers)))
    if rise_time == 0.0:
        return {
            "time_edges": boundaries,
            "time_midpoints": 0.5 * (boundaries[:-1] + boundaries[1:]),
            "n_segments": n_layers.copy(),
            "dt_segments": tau_layers.copy(),
            "nominal_boundaries": boundaries,
        }

    segment_indices = []
    segment_durations = []
    half_rise = 0.5 * rise_time
    ramp_coordinate = (
        np.arange(samples_per_rise, dtype=float) + 0.5
    ) / samples_per_rise
    ramp_blend = 0.5 - 0.5 * np.cos(np.pi * ramp_coordinate)
    ramp_dt = rise_time / samples_per_rise

    for layer_index, n_value in enumerate(n_layers):
        flat_start = boundaries[layer_index]
        flat_stop = boundaries[layer_index + 1]
        if layer_index > 0:
            flat_start += half_rise
        if layer_index < n_layers.size - 1:
            flat_stop -= half_rise
        flat_duration = flat_stop - flat_start
        if flat_duration < -10.0 * np.finfo(float).eps * boundaries[-1]:
            raise ValueError("rise_time leaves a negative plateau duration.")
        if flat_duration > 0.0:
            flat_dt = float(flat_duration) / samples_per_plateau
            segment_indices.extend([float(n_value)] * samples_per_plateau)
            segment_durations.extend([flat_dt] * samples_per_plateau)

        if layer_index < n_layers.size - 1:
            next_value = n_layers[layer_index + 1]
            ramp_indices = (
                (1.0 - ramp_blend) * n_value
                + ramp_blend * next_value
            )
            segment_indices.extend(ramp_indices.tolist())
            segment_durations.extend([ramp_dt] * samples_per_rise)

    n_segments = np.asarray(segment_indices, dtype=float)
    dt_segments = np.asarray(segment_durations, dtype=float)
    time_edges = np.concatenate(([0.0], np.cumsum(dt_segments)))
    time_edges[-1] = boundaries[-1]
    return {
        "time_edges": time_edges,
        "time_midpoints": 0.5 * (time_edges[:-1] + time_edges[1:]),
        "n_segments": n_segments,
        "dt_segments": dt_segments,
        "nominal_boundaries": boundaries,
    }


def propagate_sampled_waveform(
    k,
    n_segments,
    dt_segments,
    initial_state=None,
    amplitude_loss_per_period=0.0,
    reference_period=None,
    c_0=C_0,
    eta_0=ETA_0,
):
    """Propagate ``(D, B)`` through a sampled time-varying index waveform.

    ``amplitude_loss_per_period`` is an explicit phenomenological attenuation
    exponent, matching the supplementary paper's extra imaginary-frequency
    shift. It is a tolerance surrogate rather than a microscopic loss model.
    """
    n_segments = np.asarray(n_segments, dtype=float)
    dt_segments = np.asarray(dt_segments, dtype=float)
    if (
        n_segments.ndim != 1
        or dt_segments.ndim != 1
        or n_segments.size != dt_segments.size
        or n_segments.size == 0
    ):
        raise ValueError("n_segments and dt_segments must be equal nonempty arrays.")
    if not np.all(np.isfinite(n_segments)) or np.any(n_segments <= 0.0):
        raise ValueError("n_segments must contain positive finite values.")
    if not np.all(np.isfinite(dt_segments)) or np.any(dt_segments <= 0.0):
        raise ValueError("dt_segments must contain positive finite values.")
    if not np.isfinite(k) or k <= 0.0:
        raise ValueError("k must be positive and finite.")
    if not np.isfinite(amplitude_loss_per_period) or amplitude_loss_per_period < 0.0:
        raise ValueError("amplitude_loss_per_period must be non-negative.")
    if amplitude_loss_per_period > 0.0:
        if reference_period is None or not np.isfinite(reference_period) or reference_period <= 0.0:
            raise ValueError("Positive loss requires a positive reference_period.")

    if initial_state is None:
        state = np.array([1.0, eta_0 / n_segments[0]], dtype=complex)
    else:
        state = np.asarray(initial_state, dtype=complex)
        if state.shape != (2,) or not np.all(np.isfinite(state)):
            raise ValueError("initial_state must be a finite two-component vector.")

    states = np.empty((n_segments.size + 1, 2), dtype=complex)
    states[0] = state
    for segment, (n_value, dt_value) in enumerate(
        zip(n_segments, dt_segments), start=1
    ):
        theta = k * c_0 * dt_value / n_value
        cos_theta = np.cos(theta)
        sin_theta = np.sin(theta)
        d_value, b_value = state
        state = np.array(
            [
                cos_theta * d_value
                - 1j * (n_value / eta_0) * sin_theta * b_value,
                -1j * (eta_0 / n_value) * sin_theta * d_value
                + cos_theta * b_value,
            ],
            dtype=complex,
        )
        if amplitude_loss_per_period > 0.0:
            state *= np.exp(
                -amplitude_loss_per_period * dt_value / reference_period
            )
        states[segment] = state
    return states


def normalized_waveform_energy(states, n_segments, eta_0=ETA_0):
    """Return a dimensionless complete-state energy proxy along the waveform."""
    states = np.asarray(states, dtype=complex)
    n_segments = np.asarray(n_segments, dtype=float)
    if states.shape != (n_segments.size + 1, 2):
        raise ValueError("states must have shape (len(n_segments) + 1, 2).")
    n_at_state = np.concatenate(([n_segments[0]], n_segments))
    return (
        np.abs(states[:, 0]) ** 2
        + np.abs(n_at_state * states[:, 1] / eta_0) ** 2
    )


def causal_interface_metrics(
    time_edges,
    energy,
    interface_time,
    reference_period,
    search_left_periods=15.0,
    search_right_periods=25.0,
    fit_periods=18.0,
):
    """Extract growth-decay metrics around a programmed temporal interface."""
    time_edges = np.asarray(time_edges, dtype=float)
    energy = np.asarray(energy, dtype=float)
    if (
        time_edges.ndim != 1
        or energy.ndim != 1
        or time_edges.size != energy.size
        or time_edges.size < 5
    ):
        raise ValueError("time_edges and energy must be equal 1D arrays of size >= 5.")
    if not np.all(np.isfinite(time_edges)) or np.any(np.diff(time_edges) <= 0.0):
        raise ValueError("time_edges must be finite and strictly increasing.")
    if not np.all(np.isfinite(energy)) or np.any(energy <= 0.0):
        raise ValueError("energy must contain positive finite values.")
    if not np.isfinite(interface_time) or not time_edges[0] < interface_time < time_edges[-1]:
        raise ValueError("interface_time must lie inside time_edges.")
    if not np.isfinite(reference_period) or reference_period <= 0.0:
        raise ValueError("reference_period must be positive and finite.")

    period_coordinate = (time_edges - interface_time) / reference_period
    search_mask = (
        (period_coordinate >= -search_left_periods)
        & (period_coordinate <= search_right_periods)
    )
    search_indices = np.flatnonzero(search_mask)
    peak_index = int(search_indices[np.argmax(energy[search_indices])])
    peak_period = float(period_coordinate[peak_index])
    peak_energy = float(energy[peak_index])

    amplitude_log = 0.5 * np.log(np.maximum(energy, np.finfo(float).tiny))
    left_mask = (
        (period_coordinate >= -fit_periods)
        & (period_coordinate <= -2.0)
    )
    right_coordinate = period_coordinate - peak_period
    right_mask = (
        (right_coordinate >= 2.0)
        & (right_coordinate <= fit_periods)
    )

    def fitted_slope(mask):
        if np.count_nonzero(mask) < 3:
            return float("nan")
        return float(np.polyfit(period_coordinate[mask], amplitude_log[mask], 1)[0])

    interface_index = int(np.argmin(np.abs(time_edges - interface_time)))
    return {
        "peak_index": peak_index,
        "peak_offset_periods": peak_period,
        "peak_energy": peak_energy,
        "interface_energy_fraction": float(energy[interface_index] / peak_energy),
        "peak_to_start_power": float(peak_energy / energy[0]),
        "peak_to_end_power": float(peak_energy / energy[-1]),
        "left_amplitude_slope_per_period": fitted_slope(left_mask),
        "right_amplitude_slope_per_period": fitted_slope(right_mask),
    }


def causal_readout_pass(
    metrics,
    maximum_peak_offset_periods=10.0,
    minimum_interface_energy_fraction=0.05,
    minimum_left_slope=0.02,
    maximum_right_slope=-0.02,
):
    """Apply the pre-registered causal growth-decay acceptance rule."""
    required = {
        "peak_offset_periods",
        "interface_energy_fraction",
        "left_amplitude_slope_per_period",
        "right_amplitude_slope_per_period",
    }
    if not isinstance(metrics, dict) or not required.issubset(metrics):
        raise ValueError("metrics does not contain the required causal fields.")
    thresholds = np.asarray(
        [
            maximum_peak_offset_periods,
            minimum_interface_energy_fraction,
            minimum_left_slope,
            maximum_right_slope,
        ],
        dtype=float,
    )
    if not np.all(np.isfinite(thresholds)):
        raise ValueError("causal readout thresholds must be finite.")
    values = np.asarray([metrics[key] for key in sorted(required)], dtype=float)
    if not np.all(np.isfinite(values)):
        return False
    return bool(
        abs(metrics["peak_offset_periods"]) <= maximum_peak_offset_periods
        and metrics["interface_energy_fraction"]
        >= minimum_interface_energy_fraction
        and metrics["left_amplitude_slope_per_period"] >= minimum_left_slope
        and metrics["right_amplitude_slope_per_period"] <= maximum_right_slope
    )


def gaussian_node_coherence(modulation_frequency, rms_skew, harmonics):
    """Return coherent modulation amplitude for Gaussian node-to-node skew."""
    if not np.isfinite(modulation_frequency) or modulation_frequency <= 0.0:
        raise ValueError("modulation_frequency must be positive and finite.")
    if not np.isfinite(rms_skew) or rms_skew < 0.0:
        raise ValueError("rms_skew must be non-negative and finite.")
    harmonics = np.asarray(harmonics, dtype=float)
    if harmonics.ndim != 1 or harmonics.size == 0:
        raise ValueError("harmonics must be a nonempty one-dimensional array.")
    if not np.all(np.isfinite(harmonics)) or np.any(harmonics <= 0.0):
        raise ValueError("harmonics must contain positive finite values.")
    angular_phase_rms = (
        2.0 * np.pi * modulation_frequency * rms_skew * harmonics
    )
    return np.exp(-0.5 * angular_phase_rms**2)
