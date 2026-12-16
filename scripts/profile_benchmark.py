"""Run the synthetic profiler overhead fixture and optionally export its timeline."""
import argparse
import json
from pathlib import Path
import platform
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trace", type=Path)
    args = parser.parse_args()
    binary = ROOT / "build/test_profiler"
    report = json.loads(subprocess.check_output([str(binary), "--benchmark"], text=True))
    report["environment"] = {"system": platform.system(), "machine": platform.machine(),
                             "python": platform.python_version(),
                             "reproduction_build_command": "python3 -B scripts/build_and_test.py (C++17 O3 -Werror profiler target)"}
    report["scope"] = ("C++17 synthetic CPU feedforward model, one caller, reused output/arena, "
                       "50 disabled warmups, 2000 alternating-order calls per mode/batch. "
                       "Reset, export, allocation and parity checks are outside request timings. "
                       "FusedLinear layer 0, FusedLinear layer 1, Softmax mean times are "
                       "instrumented measurements including clock overhead. No network, "
                       "attention, C++20 engine, throughput or production capacity claim.")
    for batch in report["batches"]:
        off = batch["disabled"]["p50_ns"]
        on = batch["enabled"]["p50_ns"]
        batch["p50_overhead_ns"] = on - off
        batch["p50_overhead_percent"] = (on / off - 1) * 100
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    if args.trace:
        payload = json.loads(subprocess.check_output([str(binary), "--trace"], text=True))
        args.trace.parent.mkdir(parents=True, exist_ok=True)
        args.trace.write_text(json.dumps(payload["trace"], indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
