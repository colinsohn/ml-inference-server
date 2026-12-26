"""Required C++20/PyTorch/ONNX Runtime parity on one fixed synthetic fixture."""
import argparse
import hashlib
import json
import os
import math
from pathlib import Path
import platform
import random
import struct
import subprocess
import sys
import tempfile
import time

from python.exporter import ACT_NONE, ACT_RELU, export_mlis_model

ROOT = Path(__file__).resolve().parents[1]
SAMPLES, INPUT_DIM, OUTPUT_DIM = 1000, 16, 4
MODEL_SEED, INPUT_SEED = 20261210, 20261211


def metrics(actual, reference, rows=SAMPLES, cols=OUTPUT_DIM):
    """Reject empty/truncated/non-finite probabilities before reporting errors."""
    for values in (actual, reference):
        if len(values) != rows or any(len(row) != cols for row in values):
            raise ValueError("prediction shape does not match the declared sample grid")
        for row in values:
            if any(not math.isfinite(v) or not 0 <= v <= 1 for v in row) or abs(sum(row) - 1) > 1e-5:
                raise ValueError("invalid probability distribution")
    differences = sorted(abs(a - b) for ar, rr in zip(actual, reference) for a, b in zip(ar, rr))
    agreement = sum(max(range(cols), key=lambda c: a[c]) == max(range(cols), key=lambda c: r[c])
                    for a, r in zip(actual, reference))
    return {"max_absolute_error": max(differences), "mae": sum(differences) / len(differences),
            "rmse": math.sqrt(sum(d * d for d in differences) / len(differences)),
            "p95_absolute_error": differences[math.ceil(0.95 * len(differences)) - 1],
            "top1_agreement": agreement / rows}


def fixture():
    rng = random.Random(MODEL_SEED)
    dims = (INPUT_DIM, 64, 32, OUTPUT_DIM)
    layers = []
    for i, (in_dim, out_dim) in enumerate(zip(dims, dims[1:])):
        layers.append({"in_features": in_dim, "out_features": out_dim,
                       "weights": [rng.uniform(-0.25, 0.25) for _ in range(in_dim * out_dim)],
                       "bias": [rng.uniform(-0.05, 0.05) for _ in range(out_dim)],
                       "activation": ACT_RELU if i < 2 else ACT_NONE, "use_layer_norm": False})
    rng = random.Random(INPUT_SEED)
    inputs = [[rng.uniform(-1, 1) for _ in range(INPUT_DIM)] for _ in range(SAMPLES)]
    return layers, inputs


def run_audit(probe):
    os.environ["ORT_DISABLE_TELEMETRY"] = "1"
    # Required dependencies: missing runtimes raise an error, never a skipped/pass result.
    import numpy as np
    import onnx
    from onnx import helper, numpy_helper, TensorProto
    import onnxruntime as ort
    ort.disable_telemetry_events()
    import torch
    if sys.byteorder != "little":
        raise RuntimeError("the existing MLIS fixture format requires little-endian host order")
    if not Path(probe).is_file():
        raise RuntimeError("build cross_runtime_probe before running this audit")
    started = time.perf_counter()
    torch.set_num_threads(1)
    layers, inputs = fixture()
    inputs = np.asarray(inputs, dtype=np.float32)
    with tempfile.TemporaryDirectory(prefix="cross-runtime-") as tmp:
        tmp = Path(tmp)
        model_path = tmp / "model.mlis"
        export_mlis_model(layers, model_path)
        input_bytes = struct.pack("<II", SAMPLES, INPUT_DIM) + inputs.astype("<f4").tobytes()
        (tmp / "input.bin").write_bytes(input_bytes)
        subprocess.run([str(Path(probe).resolve()), str(model_path), str(tmp / "input.bin"), str(tmp / "cpp.json")],
                       check=True, capture_output=True, text=True, timeout=60)
        cpp = json.loads((tmp / "cpp.json").read_text())
        if cpp["rows"] != SAMPLES or cpp["cols"] != OUTPUT_DIM or len(cpp["quantized_layers"]) != len(layers):
            raise ValueError("C++ probe metadata mismatch")

        def execute(quantized):
            tensors, nodes = [], []
            x = "input"
            value = torch.from_numpy(inputs.copy())
            for i, layer in enumerate(layers):
                shape = (layer["out_features"], layer["in_features"])
                weights = np.asarray(layer["weights"], dtype=np.float32).reshape(shape)
                bias = np.asarray(layer["bias"], dtype=np.float32)
                w_name, b_name = f"w{i}", f"b{i}"
                if quantized:
                    # Execution parity uses the actual C++ quantization cache;
                    # quantizer correctness/error bounds are tested separately.
                    cache = cpp["quantized_layers"][i]
                    if (len(cache["weights"]) != weights.size or len(cache["scales"]) != shape[0]
                            or any(type(v) is not int or not -127 <= v <= 127 for v in cache["weights"])
                            or any(not math.isfinite(s) or s <= 0 for s in cache["scales"])):
                        raise ValueError("invalid C++ quantization cache")
                    qw = np.asarray(cache["weights"], dtype=np.int8).reshape(shape)
                    scales = np.asarray(cache["scales"], dtype=np.float32)
                    weights = qw.astype(np.float32) * scales[:, None]
                    tensors += [numpy_helper.from_array(qw, f"qw{i}"), numpy_helper.from_array(scales, f"s{i}"),
                                numpy_helper.from_array(np.zeros(shape[0], dtype=np.int8), f"z{i}")]
                    nodes.append(helper.make_node("DequantizeLinear", [f"qw{i}", f"s{i}", f"z{i}"], [w_name], axis=0))
                else:
                    tensors.append(numpy_helper.from_array(weights, w_name))
                tensors.append(numpy_helper.from_array(bias, b_name))
                out = f"linear{i}"
                nodes.append(helper.make_node("Gemm", [x, w_name, b_name], [out], transB=1))
                with torch.no_grad():
                    value = torch.nn.functional.linear(value, torch.from_numpy(weights.copy()), torch.from_numpy(bias))
                if layer["activation"] == ACT_RELU:
                    nodes.append(helper.make_node("Relu", [out], [f"relu{i}"]))
                    out = f"relu{i}"
                    value = torch.relu(value)
                x = out
            nodes.append(helper.make_node("Softmax", [x], ["output"], axis=1))
            value = torch.softmax(value, dim=1)
            graph = helper.make_graph(nodes, "weight_only_parity", [helper.make_tensor_value_info("input", TensorProto.FLOAT, [None, INPUT_DIM])],
                                      [helper.make_tensor_value_info("output", TensorProto.FLOAT, [None, OUTPUT_DIM])], tensors)
            model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
            model.ir_version = 10
            onnx.checker.check_model(model)
            options = ort.SessionOptions()
            options.intra_op_num_threads = options.inter_op_num_threads = 1
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
            session = ort.InferenceSession(model.SerializeToString(), options, providers=["CPUExecutionProvider"])
            if session.get_providers() != ["CPUExecutionProvider"]:
                raise RuntimeError("unexpected ONNX Runtime execution provider")
            actual = session.run(["output"], {"input": inputs})[0]
            return value.numpy().tolist(), actual.tolist(), hashlib.sha256(model.SerializeToString()).hexdigest()

        torch_fp, ort_fp, fp_hash = execute(False)
        torch_q, ort_q, q_hash = execute(True)
        pairs = {"cpp_fp32_vs_torch": (cpp["fp32"], torch_fp), "onnx_fp32_vs_torch": (ort_fp, torch_fp),
                 "cpp_int8_vs_torch_dequantized": (cpp["int8"], torch_q),
                 "onnx_int8_dequantized_vs_torch": (ort_q, torch_q)}
        comparisons = {name: metrics(a, b) for name, (a, b) in pairs.items()}
        for name, result in comparisons.items():
            tolerance = 5e-6 if "int8" in name else 1e-6
            if result["max_absolute_error"] >= tolerance:
                raise RuntimeError(f"cross-runtime tolerance failed: {name}")
        approximation = metrics(cpp["int8"], cpp["fp32"])
        if approximation["max_absolute_error"] >= 0.02 or approximation["top1_agreement"] < 0.95:
            raise RuntimeError("frozen weight-only approximation threshold failed")
        report = {"format_version": 1, "status": "passed", "samples": SAMPLES,
                  "model_seed": MODEL_SEED, "input_seed": INPUT_SEED, "model_dims": [16, 64, 32, 4],
                  "activation": "ReLU hidden, terminal softmax; no layer norm",
                  "versions": {"python": platform.python_version(), "torch": torch.__version__, "onnx": onnx.__version__,
                               "onnxruntime": ort.__version__, "numpy": np.__version__, "platform": platform.platform()},
                  "providers": ["CPUExecutionProvider"], "onnx_opset": 17, "onnx_ir": 10,
                  "onnx_optimization": "disabled", "threads_per_runtime": 1,
                  "hashes": {"mlis_model": hashlib.sha256(model_path.read_bytes()).hexdigest(),
                             "input_bytes": hashlib.sha256(input_bytes).hexdigest(), "onnx_fp32": fp_hash, "onnx_int8_weights": q_hash},
                  "runtime_comparisons": comparisons, "cpp_weight_approximation": approximation,
                  "limits": {"fp32_max_absolute_error_below": 1e-6, "int8_execution_max_absolute_error_below": 5e-6,
                             "weight_approximation_max_error_below": 0.02, "weight_approximation_agreement_at_least": 0.95},
                  "scope": "synthetic untrained C++20/PyTorch/ONNX CPU fixture; INT8 weight initializers use per-axis DequantizeLinear then FP32 Gemm; not integer-only kernels, C++17 HTTP parity, labels/task accuracy or latency benchmarking"}
    report["elapsed_seconds"] = round(time.perf_counter() - started, 6)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", type=Path, default=ROOT / "build/cross_runtime_probe")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = json.dumps(run_audit(args.probe), indent=2) + "\n"
    if args.output:
        with args.output.open("x", encoding="utf-8") as fh:
            fh.write(result)
    print(result, end="")
