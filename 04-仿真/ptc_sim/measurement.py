"""Validation contract for measured DTL calibration and waveform data."""

import json
from pathlib import Path

import numpy as np

from .waveform import gaussian_node_coherence


REQUIRED_STATE_LABELS = (
    "right_binary_low",
    "internal_fixed",
    "left_clean",
    "right_binary_high",
)


def load_dtl_measurement_bundle(path):
    """Load a JSON measurement bundle without interpreting its values."""
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("The DTL measurement bundle must be a JSON object.")
    return data


def validate_dtl_measurement_bundle(
    bundle,
    readout_window="early",
    base_directory=None,
    require_files=False,
):
    """Validate whether measured data can unlock the full-circuit gate.

    ``readout_window`` selects the residual optical-time requirement: 0.10%
    for the first eight periods or 0.02% for an 18-period sustained readout.
    Missing values are reported separately from measured values that fail.
    """
    if not isinstance(bundle, dict):
        raise ValueError("bundle must be a dictionary.")
    if readout_window not in {"early", "sustained"}:
        raise ValueError("readout_window must be 'early' or 'sustained'.")

    checks = []
    base_directory = (
        Path(base_directory).resolve() if base_directory is not None else None
    )

    def add_check(name, status, value, limit, message):
        checks.append(
            {
                "name": name,
                "status": status,
                "value": value,
                "limit": limit,
                "message": message,
            }
        )

    def finite_number(value):
        return isinstance(value, (int, float)) and np.isfinite(value)

    data_status = bundle.get("metadata", {}).get("data_status")
    add_check(
        "measurement_status",
        "pass" if data_status == "measured" else "incomplete",
        data_status,
        "measured",
        "Mark the bundle as measured only after replacing template values.",
    )

    operating = bundle.get("operating_point", {})
    sequence_profile = operating.get("sequence_profile")
    modulation_frequency = operating.get("modulation_frequency_Hz")
    rise_time = operating.get("rise_time_s")
    residual_optical_time = operating.get(
        "rms_residual_optical_time_fraction"
    )
    usable_harmonic = operating.get("usable_harmonic")

    profile_windows = {
        "compact_pilot_12_32": (0.40e-6, 129.23815236976426e6),
        "long_storage_48_96": (1.20e-6, 129.23815236976426e6),
    }
    if sequence_profile in profile_windows:
        add_check(
            "sequence_profile",
            "pass",
            sequence_profile,
            "registered compact or long-storage profile",
            "The linear-window gate will use the selected sequence length.",
        )
    else:
        add_check(
            "sequence_profile",
            "incomplete",
            sequence_profile,
            "compact_pilot_12_32 or long_storage_48_96",
            "Select the registered temporal sequence before validation.",
        )

    if finite_number(modulation_frequency) and modulation_frequency > 0.0:
        add_check(
            "modulation_frequency",
            "pass",
            float(modulation_frequency),
            "> 0 Hz",
            "Operating modulation frequency is present.",
        )
    else:
        add_check(
            "modulation_frequency",
            "incomplete",
            modulation_frequency,
            "> 0 Hz",
            "Provide the calibrated operating modulation frequency.",
        )

    normalized_edge = None
    if (
        finite_number(modulation_frequency)
        and modulation_frequency > 0.0
        and finite_number(rise_time)
        and rise_time >= 0.0
    ):
        normalized_edge = float(modulation_frequency * rise_time)
        edge_pass = normalized_edge <= 0.0325
        add_check(
            "phase_compensated_edge",
            "pass" if edge_pass else "fail",
            normalized_edge,
            "f_mod * t_r <= 0.0325",
            "Finite-edge gate after optical-time compensation.",
        )
    else:
        add_check(
            "phase_compensated_edge",
            "incomplete",
            None,
            "f_mod * t_r <= 0.0325",
            "Provide the measured 10-90% transition time.",
        )

    optical_limit = 0.001 if readout_window == "early" else 0.0002
    if finite_number(residual_optical_time) and residual_optical_time >= 0.0:
        optical_pass = residual_optical_time <= optical_limit
        add_check(
            "residual_optical_time",
            "pass" if optical_pass else "fail",
            float(residual_optical_time),
            f"<= {optical_limit}",
            f"State-dependent optical-time residual for {readout_window} readout.",
        )
    else:
        add_check(
            "residual_optical_time",
            "incomplete",
            residual_optical_time,
            f"<= {optical_limit}",
            "Provide the residual after per-state phase compensation.",
        )

    states = bundle.get("state_calibration")
    state_by_label = {}
    if isinstance(states, list):
        state_by_label = {
            state.get("label"): state
            for state in states
            if isinstance(state, dict) and isinstance(state.get("label"), str)
        }
    missing_states = [
        label for label in REQUIRED_STATE_LABELS if label not in state_by_label
    ]
    if missing_states:
        add_check(
            "four_state_calibration",
            "incomplete",
            missing_states,
            "all four named states",
            "Add every required DTL state calibration row.",
        )
    else:
        state_issues = []
        maximum_relative_error = 0.0
        for label in REQUIRED_STATE_LABELS:
            state = state_by_label[label]
            target = state.get("target_n_eff")
            measured = state.get("measured_n_eff")
            impedance = state.get("z_eff_ohm")
            attenuation = state.get("attenuation_np_per_m")
            if not (
                finite_number(target)
                and target > 0.0
                and finite_number(measured)
                and measured > 0.0
                and finite_number(impedance)
                and impedance > 0.0
                and finite_number(attenuation)
                and attenuation >= 0.0
            ):
                state_issues.append(label)
                continue
            maximum_relative_error = max(
                maximum_relative_error,
                abs(float(measured) / float(target) - 1.0),
            )
        if state_issues:
            add_check(
                "four_state_calibration",
                "incomplete",
                state_issues,
                "n_eff, impedance and attenuation for each state",
                "Complete the numerical calibration fields.",
            )
        else:
            state_pass = maximum_relative_error <= 0.005
            add_check(
                "four_state_calibration",
                "pass" if state_pass else "fail",
                maximum_relative_error,
                "maximum |n_meas/n_target - 1| <= 0.005",
                "Four-state effective-index setpoint accuracy.",
            )

    node_data = bundle.get("node_waveforms", {})
    node_count = node_data.get("node_count")
    rms_skew = node_data.get("rms_timing_skew_s")
    waveform_file = node_data.get("waveform_file")
    coherence = None
    if (
        node_count == 64
        and finite_number(rms_skew)
        and rms_skew >= 0.0
        and finite_number(modulation_frequency)
        and modulation_frequency > 0.0
        and finite_number(usable_harmonic)
        and usable_harmonic >= 1.0
        and isinstance(waveform_file, str)
        and waveform_file.strip()
    ):
        coherence = float(
            gaussian_node_coherence(
                modulation_frequency,
                rms_skew,
                np.array([usable_harmonic], dtype=float),
            )[0]
        )
        waveform_exists = True
        if require_files:
            waveform_path = Path(waveform_file)
            if not waveform_path.is_absolute() and base_directory is not None:
                waveform_path = base_directory / waveform_path
            waveform_exists = waveform_path.is_file()
        node_pass = coherence >= 0.9 and waveform_exists
        add_check(
            "node_waveform_coherence",
            "pass" if node_pass else "fail",
            coherence,
            ">= 0.9",
            "Coherent modulation amplitude and raw all-node waveform file.",
        )
    else:
        add_check(
            "node_waveform_coherence",
            "incomplete",
            None,
            "64 nodes, waveform file, measured skew and usable harmonic",
            "Provide the all-node waveform summary and raw waveform path.",
        )

    s_parameters = bundle.get("s_parameters", {})
    s_parameter_file = s_parameters.get("data_file")
    if isinstance(s_parameter_file, str) and s_parameter_file.strip():
        s_parameter_exists = True
        if require_files:
            s_parameter_path = Path(s_parameter_file)
            if not s_parameter_path.is_absolute() and base_directory is not None:
                s_parameter_path = base_directory / s_parameter_path
            s_parameter_exists = s_parameter_path.is_file()
        add_check(
            "s_parameters",
            "pass" if s_parameter_exists else "fail",
            s_parameter_file,
            "non-empty measured data path",
            "Bias- and frequency-dependent S-parameter file is declared and present.",
        )
    else:
        add_check(
            "s_parameters",
            "incomplete",
            s_parameter_file,
            "non-empty measured data path",
            "Provide measured S-parameter data for all candidate biases.",
        )

    linear_window = bundle.get("linear_window", {})
    measured_window = linear_window.get("duration_s")
    required_window = None
    if (
        finite_number(modulation_frequency)
        and modulation_frequency > 0.0
        and sequence_profile in profile_windows
    ):
        base_window, reference_frequency = profile_windows[sequence_profile]
        required_window = (
            base_window * reference_frequency / modulation_frequency
        )
    if (
        finite_number(measured_window)
        and measured_window > 0.0
        and required_window is not None
    ):
        window_pass = measured_window >= required_window
        add_check(
            "linear_observation_window",
            "pass" if window_pass else "fail",
            float(measured_window),
            f">= {required_window}",
            "Unsaturated linear window including sequence and acquisition margin.",
        )
    else:
        add_check(
            "linear_observation_window",
            "incomplete",
            measured_window,
            "frequency-scaled minimum window",
            "Provide the measured unsaturated linear observation window.",
        )

    statuses = [check["status"] for check in checks]
    if "incomplete" in statuses:
        status = "blocked-incomplete-data"
    elif "fail" in statuses:
        status = "fail"
    else:
        status = "pass"
    return {
        "status": status,
        "readout_window": readout_window,
        "checks": checks,
        "derived": {
            "normalized_edge": normalized_edge,
            "node_coherence": coherence,
            "required_linear_window_s": required_window,
        },
    }
