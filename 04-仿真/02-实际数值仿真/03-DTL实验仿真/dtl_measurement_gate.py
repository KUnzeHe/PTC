"""Validate a measured DTL bundle before full-circuit simulation."""

import argparse
import json
import sys
from pathlib import Path

SIMULATION_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SIMULATION_DIR))

import ptc_sim as sim


DEFAULT_BUNDLE = (
    Path(__file__).resolve().parent
    / "配置"
    / "dtl_measurement_bundle_template.json"
)


def main():
    parser = argparse.ArgumentParser(
        description="Validate DTL calibration and all-node waveform data."
    )
    parser.add_argument("bundle", nargs="?", type=Path, default=DEFAULT_BUNDLE)
    parser.add_argument(
        "--readout-window",
        choices=("early", "sustained"),
        default="early",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    bundle = sim.load_dtl_measurement_bundle(args.bundle)
    result = sim.validate_dtl_measurement_bundle(
        bundle,
        readout_window=args.readout_window,
        base_directory=args.bundle.resolve().parent,
        require_files=True,
    )
    output = args.output or sim.result_path("dtl", "dtl_measurement_gate.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"DTL measurement gate: {result['status']}")
    for check in result["checks"]:
        print(f"{check['status'].upper():10s} {check['name']}: {check['message']}")
    print(f"saved {output}")


if __name__ == "__main__":
    main()
