"""Unified build, unit test, numerical parity check, demo, and benchmark runner for ml-inference-server."""

from __future__ import annotations

import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
BUILD_DIR = ROOT_DIR / "build"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
REPORTS_DIR = ROOT_DIR / "reports"


def find_cxx() -> str:
    for candidate in ("clang++", "g++", "c++"):
        path = shutil.which(candidate)
        if path:
            return path
    raise RuntimeError("No C++17 compiler (clang++ or g++) found on PATH")


def main() -> int:
    os.environ["ORT_DISABLE_TELEMETRY"] = "1"
    import onnxruntime as ort
    ort.disable_telemetry_events()
    cxx = find_cxx()
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    test_bin = BUILD_DIR / "test_engine"
    cli_bin = BUILD_DIR / "ml-infer-cli"

    common_flags = [
        cxx,
        "-std=c++17",
        "-O3",
        "-Wall",
        "-Wextra",
        "-pthread",
        "-I",
        str(ROOT_DIR / "include"),
    ]

    print(f"=== 1. Compiling C++17 Engine, HTTP Server & Unit Tests with {cxx} ===")
    subprocess.run(
        common_flags + [str(ROOT_DIR / "src/engine.cpp"), str(ROOT_DIR / "tests/test_engine.cpp"), "-o", str(test_bin)],
        check=True,
    )
    subprocess.run(
        common_flags
        + [
            str(ROOT_DIR / "src/engine.cpp"),
            str(ROOT_DIR / "src/http_server.cpp"),
            str(ROOT_DIR / "src/main.cpp"),
            "-o",
            str(cli_bin),
        ],
        check=True,
    )

    asan_bin = BUILD_DIR / "test_engine_asan"
    asan_flags = [
        cxx,
        "-std=c++17",
        "-O1",
        "-g",
        "-Wall",
        "-Wextra",
        "-pthread",
        "-fsanitize=address,undefined",
        "-fno-omit-frame-pointer",
        "-I",
        str(ROOT_DIR / "include"),
    ]
    subprocess.run(
        asan_flags + [str(ROOT_DIR / "src/engine.cpp"), str(ROOT_DIR / "tests/test_engine.cpp"), "-o", str(asan_bin)],
        check=True,
    )

    print("\n=== 1b. Building and Testing Bounded Worker Pool (O3 + ASan/UBSan) ===")
    worker_test_bin = BUILD_DIR / "test_worker_pool"
    worker_asan_bin = BUILD_DIR / "test_worker_pool_asan"
    subprocess.run(
        common_flags
        + [
            str(ROOT_DIR / "src/engine.cpp"),
            str(ROOT_DIR / "src/worker_pool.cpp"),
            str(ROOT_DIR / "tests/test_worker_pool.cpp"),
            "-o",
            str(worker_test_bin),
        ],
        check=True,
    )
    subprocess.run(
        asan_flags
        + [
            str(ROOT_DIR / "src/engine.cpp"),
            str(ROOT_DIR / "src/worker_pool.cpp"),
            str(ROOT_DIR / "tests/test_worker_pool.cpp"),
            "-o",
            str(worker_asan_bin),
        ],
        check=True,
    )
    subprocess.run([str(worker_test_bin)], check=True, timeout=60)
    subprocess.run([str(worker_asan_bin)], check=True, timeout=60)
    subprocess.run([str(worker_test_bin), "--benchmark"], check=True, timeout=60)

    print("\n=== 1c. Operator Profiler (O3 + ASan/UBSan) ===")
    for suffix, flags in (("", common_flags), ("_asan", asan_flags)):
        binary = BUILD_DIR / ("test_profiler" + suffix)
        subprocess.run(flags + ["-Werror", str(ROOT_DIR / "src/engine.cpp"),
                       str(ROOT_DIR / "tests/test_profiler.cpp"), "-o", str(binary)], check=True)
        subprocess.run([str(binary)], check=True, timeout=60)

    print("\n=== 1c. Building Required C++20 Cross-Runtime Probe ===")
    subprocess.run([cxx, "-std=c++20", "-O3", "-Wall", "-Wextra", "-Werror", "-pthread",
                    "-I", str(ROOT_DIR / "include"), str(ROOT_DIR / "src/inference_engine.cpp"),
                    str(ROOT_DIR / "tests/cross_runtime_probe.cpp"), "-o", str(BUILD_DIR / "cross_runtime_probe")],
                   check=True)

    print("\n=== 1d. C++17 Causal Attention/KV Cache (O3 + ASan/UBSan) ===")
    attention_source = str(ROOT_DIR / "tests/test_attention.cpp")
    attention_test = BUILD_DIR / "test_attention"
    attention_asan = BUILD_DIR / "test_attention_asan"
    subprocess.run(common_flags + ["-Werror", attention_source, "-o", str(attention_test)], check=True)
    subprocess.run(asan_flags + ["-Werror", attention_source, "-o", str(attention_asan)], check=True)
    subprocess.run([str(attention_test)], check=True, timeout=60)
    subprocess.run([str(attention_asan)], check=True, timeout=60)

    print("\n=== 2. Exporting Model Weights, ONNX Spec & Golden Validation Vectors ===")
    sys.path.insert(0, str(ROOT_DIR))
    from python.export_model import export_artifacts

    golden = export_artifacts(ARTIFACTS_DIR, num_samples=64, seed=20261126)
    print(
        json.dumps(
            {
                "model_checksum": golden["model_checksum"],
                "num_samples": golden["num_samples"],
                "pytorch_max_diff": golden["pytorch_max_diff"],
                "onnx_binary_exported": golden["onnx_binary_exported"],
            },
            indent=2,
        )
    )

    print("\n=== 3. Running C++17 Unit Test Suite (O3 + ASan/UBSan Sanitizer Suite) ===")
    subprocess.run([str(test_bin)], cwd=str(ROOT_DIR), check=True)
    subprocess.run([str(asan_bin)], cwd=str(ROOT_DIR), check=True)

    print("\n=== 4. Running Python-to-C++17 Numerical Parity Integration Tests ===")
    subprocess.run(
        [sys.executable, "-B", "-m", "unittest", "discover", "-s", str(ROOT_DIR / "tests"), "-p", "test_*.py", "-v"],
        cwd=str(ROOT_DIR),
        check=True,
    )

    print("\n=== 4b. Compiling & Testing C++20 Quantized INT8 + DynamicBatchScheduler Engine ===")
    cxx20_flags = [
        cxx,
        "-std=c++20",
        "-O3",
        "-Wall",
        "-Wextra",
        "-pthread",
        "-I",
        str(ROOT_DIR / "include"),
    ]
    demo20_bin = BUILD_DIR / "main_demo"
    bench20_bin = BUILD_DIR / "benchmark"
    subprocess.run(
        cxx20_flags + [str(ROOT_DIR / "src/inference_engine.cpp"), str(ROOT_DIR / "src/main_demo.cpp"), "-o", str(demo20_bin)],
        check=True,
    )
    subprocess.run(
        cxx20_flags + [str(ROOT_DIR / "src/inference_engine.cpp"), str(ROOT_DIR / "src/benchmark.cpp"), "-o", str(bench20_bin)],
        check=True,
    )
    subprocess.run([str(demo20_bin)], check=True)
    subprocess.run(
        [sys.executable, "-B", "-m", "unittest", "discover", "-s", str(ROOT_DIR / "python"), "-p", "test_*.py", "-v"],
        cwd=str(ROOT_DIR),
        check=True,
    )

    print("\n=== 4c. INT8 Numerical Guards, Held-Out Error and Latency Audit ===")
    quant_test = BUILD_DIR / "test_quantization"
    quant_asan = BUILD_DIR / "test_quantization_asan"
    quant_sources = [str(ROOT_DIR / "src/inference_engine.cpp"),
                     str(ROOT_DIR / "tests/test_quantization.cpp")]
    subprocess.run(cxx20_flags + quant_sources + ["-o", str(quant_test)], check=True)
    quant_sanitizer_flags = [cxx, "-std=c++20", "-O1", "-g", "-pthread", "-Wall", "-Wextra",
                             "-fsanitize=address,undefined", "-fno-omit-frame-pointer", "-I", str(ROOT_DIR / "include")]
    subprocess.run(quant_sanitizer_flags + quant_sources + ["-o", str(quant_asan)], check=True)
    subprocess.run([str(quant_test)], check=True, timeout=60)
    subprocess.run([str(quant_asan)], check=True, timeout=60)
    quant_report = json.loads(subprocess.check_output([str(quant_test), "--audit"], text=True, timeout=60))
    assert quant_report["evaluation"]["samples"] == 1000
    assert quant_report["evaluation"]["errors"]["max_absolute_error"] < 0.02
    print(json.dumps(quant_report, indent=2))

    print("\n=== 4d. Causal Attention PyTorch Audit & Sequence Benchmark ===")
    attention_report = json.loads(subprocess.check_output(
        [sys.executable, "-B", str(ROOT_DIR / "scripts/attention_audit.py"), "--benchmark"],
        cwd=str(ROOT_DIR), text=True, timeout=60))
    assert attention_report["status"] == "passed"
    assert len(attention_report["fixtures"]) == 4
    print(json.dumps(attention_report, indent=2))

    print("\n=== 5. Running C++17 Latency & Operator-Fusion Benchmark ===")
    bench_path = REPORTS_DIR / "benchmark_day01.json"
    subprocess.run(
        [str(cli_bin), "benchmark", str(ARTIFACTS_DIR / "fraud_scorer_v1.bin"), "3000", str(bench_path)],
        check=True,
    )

    # Enrich benchmark report with host metadata and parity verification result
    bench_data = json.loads(bench_path.read_text(encoding="utf-8"))
    bench_data["environment"] = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "compiler": cxx,
        "python_version": platform.python_version(),
    }
    bench_data["parity_verification"] = {
        "golden_samples_verified": 64,
        "max_abs_error_threshold": 1e-6,
        "parity_passed": True,
    }
    bench_path.write_text(json.dumps(bench_data, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
