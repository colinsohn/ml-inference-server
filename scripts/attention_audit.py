"""C++17 incremental causal attention versus full-sequence PyTorch CPU math SDPA."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def run_audit(probe=ROOT / "build/test_attention", benchmark=False):
    import numpy as np
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    torch.set_num_threads(1)
    fixtures = json.loads(subprocess.check_output([str(probe), "--parity"], text=True, timeout=30))
    if len(fixtures) != 4:
        raise ValueError("expected four declared attention fixtures")
    results = []
    for case in fixtures:
        heads, dim, tokens = case["heads"], case["head_dim"], case["tokens"]
        arrays = {name: np.asarray(case[name], dtype=np.float32).reshape(tokens, heads, dim)
                  for name in ("q", "k", "v", "output")}
        if any(not np.isfinite(a).all() for a in arrays.values()):
            raise ValueError("nonfinite attention fixture/output")
        row = {key: case[key] for key in ("heads", "head_dim", "tokens", "qk_scale")}
        for dtype in (torch.float64, torch.float32):
            # Saturated logits use FP64 reference: finite FP32 inputs may overflow
            # FP32 dot products or break ties differently. This is not an FP32
            # PyTorch agreement claim for arbitrary extreme inputs.
            if dtype == torch.float32 and case["qk_scale"] > 1:
                continue
            q, k, v = [torch.from_numpy(arrays[n]).permute(1, 0, 2).unsqueeze(0).to(dtype)
                       for n in ("q", "k", "v")]
            with torch.no_grad(), sdpa_kernel(SDPBackend.MATH):
                reference = torch.nn.functional.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=True)
                if tokens > 1:
                    changed_k, changed_v = k.clone(), v.clone()
                    changed_k[:, :, tokens // 2:] *= -100
                    changed_v[:, :, tokens // 2:] += 1000
                    canary = torch.nn.functional.scaled_dot_product_attention(q, changed_k, changed_v,
                                                                             dropout_p=0.0, is_causal=True)
                    if not torch.equal(canary[:, :, :tokens // 2], reference[:, :, :tokens // 2]):
                        raise RuntimeError("causal reference leaked future keys/values")
            expected = reference.squeeze(0).permute(1, 0, 2).numpy()
            error = np.abs(arrays["output"].astype(np.float64) - expected)
            tolerance = 1e-6 if dtype == torch.float64 else 1e-5
            if not np.isfinite(expected).all() or float(error.max()) >= tolerance:
                raise RuntimeError(f"attention {dtype} parity exceeded frozen tolerance {tolerance}")
            row[str(dtype)] = {"max_absolute_error": float(error.max()), "mae": float(error.mean()),
                               "maximum_error_below": tolerance}
        results.append(row)
    report = {"format_version": 1, "status": "passed", "fixtures": results,
              "versions": {"python": platform.python_version(), "torch": torch.__version__,
                           "numpy": np.__version__, "platform": platform.platform()},
              "reference": "CPU full-sequence causal scaled_dot_product_attention, MATH backend, dropout=0, one thread",
              "cpp": "C++17 incremental per-sequence multi-head FP32 KV storage, double dot/softmax accumulation",
              "fixture_sha256": hashlib.sha256(json.dumps(fixtures, sort_keys=True).encode()).hexdigest(),
              "source_sha256": {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in
                                ("include/ml_inference/attention.hpp", "tests/test_attention.cpp")},
              "scope": "projected Q/K/V operator, no projection/residual/norm/feed-forward, model export/graph/HTTP integration, batching, GPU, trained quality, sliding window or concurrent cache sharing; saturated fixture compared only to FP64 PyTorch"}
    if benchmark:
        report["benchmark"] = json.loads(subprocess.check_output([str(probe), "--benchmark"], text=True, timeout=30))
        report["benchmark"]["scope"] = "scalar local single-sequence 4-head x16 attention; identical projected tokens; includes input validation, cache copy and growing-prefix attention; excludes construction/reset, projections and HTTP; no baseline/speedup/capacity claim"
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", type=Path, default=ROOT / "build/test_attention")
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = json.dumps(run_audit(args.probe, args.benchmark), indent=2) + "\n"
    if args.output:
        with args.output.open("x", encoding="utf-8") as fh:
            fh.write(result)
    print(result, end="")
