# ML Inference Server (`ml-inference-server`)

Start with the [fresh-clone walkthrough](WALKTHROUGH.md): one command builds in
a disposable workspace, demonstrates real loopback predictions and preserves
source-bound success/failure receipts without changing historical reports.

## C++17 causal attention and bounded KV cache

`include/ml_inference/attention.hpp` provides a per-sequence multi-head scaled
dot-product attention operator for **already projected Q/K/V**. Each call appends
one token's K/V, attends only to the accumulated causal prefix (including itself)
and writes one token into caller-allocated output. Token layout is `[head, dim]`;
cache layout is `[token, head, dim]`.

```cpp
#include "ml_inference/attention.hpp"
ml_inference::CausalAttentionKVCache cache(2, 8, 128); // heads, head dim, capacity
std::vector<float> q(16, 0.1f), k(16, 0.2f), v(16, 0.3f), output(16);
cache.decode(q, k, v, output);
cache.reset(); // Logical sequence reset; not a secure memory erase.
```

K/V remain FP32; dot products, stable max-subtracted softmax and weighted sums
use double accumulation. Construction checks dimension/byte-count overflow and
allocates all K/V and score storage. Successful decode makes no C++ heap
allocations. Input/output width, finite Q/K/V and capacity are checked before
cache/output mutation. A full cache rejects the token rather than evicting history.
An instance belongs to one sequence and one thread; reset excludes old tokens
from subsequent attention. Requested element storage is
`2 * capacity * heads * head_dim * sizeof(float) + capacity * sizeof(double)`;
allocator and object overhead are additional.

```bash
python -B scripts/build_and_test.py
# After the build, produce a new measured report without overwriting old output:
PYTHONPATH=. python -B scripts/attention_audit.py --benchmark --output /tmp/attention-audit.json
```

The unified build requires four optimized and ASan/UBSan C++ suites plus a Python
test against full-sequence causal PyTorch CPU math SDPA. Cases cover a singleton,
2 heads x 8 dimensions x 32 tokens, non-power-of-two 3 x 5 x 17, and saturated
Q/K logits. FP64-reference tolerance is `<1e-6` on all four fixtures; FP32
tolerance is `<1e-5` on the three regular-range fixtures. Saturated logits use
only the FP64 reference because FP32 dot products/rounding have a different
extreme-input error domain. Missing PyTorch fails the required test. Future-K/V
perturbation canaries verify the causal reference; C++ checks cover cache capacity,
reset/isolation, invalid shapes/NaN/Inf, extreme finite values, output aliasing and
640 successful decode calls with zero tracked `operator new` allocations.

The [measured attention report](reports/attention_kv_cache_audit.json) binds the
fixtures and operator/test source with SHA-256 and records runtime versions.
Its microbenchmark uses one scalar CPU sequence, 4 heads x 16 dimensions,
128 identical projected tokens, 20 warmup sequences and 200 measured sequences.
Reported p50/p95 are **whole-sequence** times, including validation, cache copies
and growing-prefix attention; they exclude construction/reset, projection and
HTTP work. No baseline, speedup or production-capacity claim is made.

This is an operator milestone, not a complete transformer or serving integration.
It has no Q/K/V/output projections, residual/norm/feed-forward layers, graph/model
export or HTTP integration, padding/sliding-window/GQA masks, GPU implementation,
batched sequences or trained-model quality result. Each sequence still has
quadratic total attention work as its prefix grows. The reference API is
[PyTorch scaled-dot-product attention](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html).

Low-latency **C++17 machine learning inference engine and serving runtime** with a Python/PyTorch/ONNX export pipeline, rolling FNV-1a binary weight integrity verification, pre-allocated zero-allocation `ActivationArena`, fused `Linear + Bias + LayerNorm + GELU/ReLU` operator execution, and bit-level Python-to-C++ numerical parity verification (`< 1e-6` maximum absolute error).

---

## Architecture Overview

```mermaid
flowchart LR
    PT["Python / PyTorch Model\n(FraudScorerNet · FP32)"] --> EX["Exporter & Checksum Signer\n(python/export_model.py)"]
    EX --> ONNX["ONNX Graph Artifact\n(fraud_scorer_v1.onnx / .onnx.json)"]
    EX --> BIN["Binary Weight & Graph File\n(MLIS v1 · FNV-1a Checksum)"]
    BIN --> LD["C++17 Graph Loader\n(InferenceEngine::load_from_binary)"]
    LD --> AR["Pre-Allocated ActivationArena\n(0 Heap Allocs on Hot Path)"]
    AR --> FK["Fused C++17 Kernels\n(4-Way Unrolled MatMul + LayerNorm + GELU/ReLU)"]
    FK --> SM["Numerically Stable Softmax\n(exp(x - max_x))"]
    SM --> PR["Python-to-C++ Parity Gate\n(Max Abs Error < 1e-6)"]
```

See [`ARCHITECTURE.md`](ARCHITECTURE.md) for the `MLIS` v1 binary weight specification, `ActivationArena` memory layout, operator fusion analysis, and IEEE-754 float32 parity guarantees, and [`ROADMAP.md`](ROADMAP.md) for the 21-day development roadmap.

---

## Fresh-Clone Quickstart & Runnable Demonstration

Requires a C++17 compiler (`clang++` or `g++`) and Python 3.10+:

```bash
git clone https://github.com/colinsohn/ml-inference-server.git
cd ml-inference-server

# 1. Compile C++17 engine & unit tests, export model & golden vectors, verify Python->C++ parity (< 1e-6), and run benchmark
python3 -B scripts/build_and_test.py

# 2. Run a direct C++17 batch prediction on the 64-sample golden input binary
./build/ml-infer-cli predict artifacts/fraud_scorer_v1.bin artifacts/golden_inputs.bin

# 3. Run the C++17 latency and operator-fusion benchmark across batch sizes 1..64
./build/ml-infer-cli benchmark artifacts/fraud_scorer_v1.bin 3000 reports/benchmark_day01.json

# 4. Launch the loopback HTTP/1.1 inference server (127.0.0.1:8080, 4 worker threads, max queue depth 64)
./build/ml-infer-cli serve artifacts/fraud_scorer_v1.bin fraud_scorer 8080 4 64
```

---

## Verified Numerical Parity & Integrity Checks

1. **C++17 Operator & Arena Unit Tests ([`tests/test_engine.cpp`](tests/test_engine.cpp))**:
   - 4-way loop-unrolled `op_matmul_bias` exactness and `ReLU` clamping.
   - `op_layer_norm_inplace` zero-mean (`|mean| < 1e-6`) and unit-variance (`|var - 1| < 1e-4`) invariance.
   - `op_softmax_inplace` numerical stability under extreme logits (`+1000.0f`, zero `NaN`/`Inf`).
   - Exact equivalence between `forward_fused_into` (using `ActivationArena`) and `forward_unfused` (`max_abs_diff < 1e-6`), with zero arena capacity growth across repeated passes.
2. **Python / PyTorch / ONNX to C++17 End-to-End Parity ([`tests/test_parity.py`](tests/test_parity.py))**:
   - Exports the 3-layer fraud risk scoring network (`16 -> 64 [LayerNorm + GELU] -> 32 [ReLU] -> 4 [Softmax]`, FNV-1a checksum `3103579866`) and 64 seeded test vectors (`256` output probabilities).
   - Verifies maximum absolute error between Python reference / PyTorch and the C++17 binary is **`< 1e-6`**.
   - Flips a single byte in the binary weights file and verifies `InferenceEngine::load_from_binary` deterministically rejects the corrupted model.

---

## Reproducible C++17 Performance Benchmark ([`reports/benchmark_day01.json`](reports/benchmark_day01.json))

Measured on Apple Silicon (`arm64`, `Apple clang 21.0.0 -std=c++17 -O3`, `SIMD backend = ARM_NEON`, `3,000` timed iterations per batch size after `200` warmup iterations):

| Batch Size | Fused Arena `p50` (µs) | Fused Arena `p95` (µs) | Fused Arena `p99` (µs) | Fused Throughput (items/s) | Unfused Baseline `mean` (µs) | Arena Speedup | Arena Memory Used (floats) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **1** | **1.125 µs** | **1.125 µs** | **1.209 µs** | **862,089.5 /s** | 1.167 µs | **1.04x** | 96 (`384 B`) |
| **8** | **6.750 µs** | **7.875 µs** | **8.000 µs** | **1,142,993.2 /s** | 5.726 µs | 0.82x | 768 (`3.0 KB`) |
| **16** | **10.917 µs** | **11.167 µs** | **13.293 µs** | **1,466,649.0 /s** | 10.240 µs | 0.94x | 1,536 (`6.0 KB`) |
| **32** | **20.708 µs** | **22.000 µs** | **27.502 µs** | **1,524,597.0 /s** | 19.631 µs | 0.94x | 3,072 (`12.0 KB`) |
| **64** | **42.791 µs** | **48.752 µs** | **57.794 µs** | **1,474,120.4 /s** | 41.482 µs | 0.96x | 6,144 (`24.0 KB`) |

### Key Engineering Findings
- **ARM NEON SIMD Batch Throughput (`1.525M items/sec` at `batch_size = 32`)**: Adding compile-time `ARM_NEON` / `X86_AVX2` FMA vectorization (`vfmaq_f32`) cut `batch_size = 32` `p50` latency from `31.63 µs` down to **`20.71 µs`** (+46% throughput gain) and `batch_size = 64` `p50` latency from `65.67 µs` down to **`42.79 µs`** (+43% throughput gain).
- **Zero-Allocation Hot Path & Dynamic Batching**: `ActivationArena` sustains `0` heap reallocations across repeated forward passes and inside `DynamicBatcher`, which coalesces requests under `max_batch_size` / `max_queue_delay_us` and sheds expired requests cleanly.
- **Multi-Model HTTP/1.1 Serving, Admission Control & Sanitizer Verification**: `ModelRegistry` provides zero-downtime `std::shared_ptr<const InferenceEngine>` model hot-reloads behind `ModelServingPool` (one dedicated `ActivationArena` per worker with `0` steady-state heap reallocations, queue-depth + EMA delay overload shedding returning `503`, and deadline shedding returning `504`). `HttpInferenceServer` (`ml-infer-cli serve`) serves loopback-only `127.0.0.1` HTTP/1.1 (`POST /v1/models/<name>:predict`, `GET /healthz`, Prometheus `GET /metrics`, 64 KiB body cap) verified to `< 1e-6` vs. PyTorch golden outputs over TCP, and both `test_engine` (8/8 suites) and `test_worker_pool` (7/7 suites) pass under `-fsanitize=address,undefined` (`ASan`/`UBSan`).

## Bounded worker pool and cooperative cancellation

`InferenceWorkerPool` (`include/ml_inference/worker_pool.hpp`, `src/worker_pool.cpp`)
owns an immutable model copy and a fixed number of workers, each with a private,
fixed-capacity activation arena. Queue capacity limits **waiting requests**; at most
`workers + queue_capacity` requests are admitted at once. A separate maximum batch
size bounds each admitted tensor. Input shape/storage errors throw before admission.
Request/output/future storage still allocates; only the activation arenas avoid growth.

```cpp
#include "ml_inference/worker_pool.hpp"
using namespace ml_inference;
InferenceWorkerPool pool(engine, /*workers=*/4, /*queue_capacity=*/128,
                         /*max_batch_size=*/32);
pool.start();  // explicit; may also queue warmup requests before starting workers
Tensor input(1, engine.input_dim(), 0.5f);
auto request = pool.submit(std::move(input),
    InferenceWorkerPool::Clock::now() + std::chrono::milliseconds(50));
// request.cancel();  // best effort, safe while a worker is executing
InferenceResult result = request.result.get();
// Inspect result.status before using result.output.
pool.shutdown();
```

Link `src/engine.cpp` and `src/worker_pool.cpp` with C++17 and `-pthread`.
Each accepted request resolves once as `completed`, `cancelled`,
`deadline_exceeded`, or `failed`. A full queue returns a ready `overloaded` result;
a stopped pool returns `stopped`. Deadlines use a monotonic `steady_clock`.
Cancellation/deadlines are checked before and after inference: executing kernels
are not preempted, and expired/cancelled outputs are discarded. Cancellation is
best effort and cannot retract an already published result; this is not a hard
real-time deadline guarantee. Cancelled queued work occupies a slot until dequeued
or shutdown. This worker pool executes caller-supplied tensor batches; it does not
yet coalesce requests with the separate `DynamicBatcher`.

`shutdown()` is terminal, cancels queued work, lets running requests finish, and
joins all workers. Repeated/concurrent shutdown calls are serialized; destruction
also shuts down. Inference exceptions become request failures and do not kill the
worker. Callers must stop using the object before its destruction.

The unified build runs seven worker-pool suites (under both `-O3` and `ASan`/`UBSan`),
including concurrent producers, serial numerical parity, overload, deadline expiry,
live cancellation/shutdown, exception isolation, and future resolution. Reproduce the
deterministic local smoke benchmark with `./build/test_worker_pool --benchmark`; the
separately scoped measurement is in [`reports/worker_pool_smoke.json`](reports/worker_pool_smoke.json).
Its tiny synthetic model and lack of network I/O make it unsuitable for comparison
with the existing fraud-scorer or production-server throughput reports.

## INT8 weight-only numerical and latency audit

The existing C++20 `mlis::LinearLayer` path uses symmetric **per-output-channel**
INT8 weights with FP32 activations, bias and accumulation. Channel scales derive
from weight ranges alone; there is no activation calibration or integer-only
arithmetic. The C++17 HTTP serving model remains FP32.

```sh
make CXX=g++ build/test_quantization
./build/test_quantization
./build/test_quantization --audit
```

The unified runner also executes the regression suite with ASan/UBSan and runs the
audit. Numerical guards reject non-finite weights/bias, malformed storage and
invalid cached scales. Tiny finite channels retain their signal rather than being
collapsed by an arbitrary `1e-12` cutoff; double-precision division avoids reciprocal
overflow, with a positive float subnormal scale floor. Failed requantization does
not partially replace cached quantized weights/scales. Directly mutating a layer's
weights still requires calling `quantize_per_channel()` before INT8 execution.

The [separate measured report](reports/int8_weight_only_audit.json) uses an untrained,
deterministic 16→64→32→4 synthetic model, 128 calibration-check samples and 1,000
separate evaluation samples (fixed seeds, uniform inputs in [-1,1]). Neither split
fits scales or tunes parameters; both only measure differences from the same
C++20 FP32 model. Evaluation MAE was `0.00089269`, maximum absolute probability
difference `0.0070138`, and top-1 agreement `99.8%`. These are **approximation
comparisons**, not classification accuracy on labelled data or PyTorch/ONNX Runtime
parity. Frozen smoke limits are max absolute error `<0.02` and agreement `>=95%`.

On this Linux x86_64/g++ 14.2 run, FP32 versus INT8 median latency was `2.223` vs
`3.034 µs` at batch 1, and `67.462` vs `91.739 µs` at batch 32 (20 warmups, 200
measurements per precision, alternating order). **INT8 was slower.** Weight-array
storage plus scales was 3,600 bytes versus 12,800 FP32 weight bytes; both caches
remain resident together, so this is not a whole-model resident-memory reduction.
Timing excludes model preparation/network queueing and is not production serving
capacity. The historical fraud-scorer and other benchmark reports remain separate.

## Required 1,000-sample cross-runtime parity

The unified build compiles `tests/cross_runtime_probe.cpp` and runs
`tests/test_cross_runtime.py` against **C++20, PyTorch CPU and ONNX Runtime CPU**.
Missing runtime dependencies or invalid/truncated predictions fail the test; they
do not become skips. Install CPU PyTorch as in CI and `requirements.txt`, then:

```sh
python3 -B scripts/build_and_test.py
PYTHONPATH=. python3 -B scripts/cross_runtime_audit.py --output /tmp/cross_runtime_parity.json
```

The standalone output must be new. The fixture is a fixed, untrained
16→64→32→4 ReLU/softmax model with no layer norm, 1,000 uniform [-1,1] generated
inputs, and separate model/input seeds. It is distinct from the C++17 GELU fraud
scorer and its HTTP tests. The report records runtime versions, CPU provider,
one-thread execution settings and SHA-256s for model/input/ONNX artifacts. Raw
models and per-sample predictions are temporary and are not committed.

Four comparisons distinguish execution error from weight approximation:

- C++ FP32 and ONNX FP32 versus PyTorch FP32 (`max abs <1e-6`).
- C++ INT8-weight execution and ONNX INT8-weight reference versus PyTorch with the
  same dequantized weight cache (`max abs <5e-6`). Quantizer correctness remains
  independently covered by the numerical/error-bound tests.
- C++ INT8 versus C++ FP32 is reported separately (`max abs <0.02`, top-choice
  agreement `>=95%`), measuring quantization approximation rather than runtime parity.

The ONNX weight reference uses actual INT8 initializers and per-output-channel
[`DequantizeLinear`](https://onnx.ai/onnx/operators/onnx__DequantizeLinear.html)
(axis 0) followed by floating-point Gemm. ONNX graph optimization is disabled for
this arithmetic reference. It does not validate integer-only ONNX kernels,
activation quantization, GPU execution, the C++17 HTTP path, all operator families,
or labelled task accuracy. Neither model nor tolerances are fitted to the inputs.

The [measured local report](reports/cross_runtime_parity.json) passed all four
runtime comparisons below `9e-8` maximum absolute difference. C++ INT8-vs-FP32
maximum difference was `0.00115782`, with `100%` top-choice agreement on this
synthetic fixture. These numbers are not classification accuracy or production
latency. The earlier weight-only latency report retains its distinct model and
measurement provenance.

## Operator profiling

Opt-in bounded C++17 per-operator timings and Chrome Trace export are documented in
[PROFILING.md](PROFILING.md), including ownership, fusion boundaries and a reproducible overhead fixture.

## Python loopback client

See [PYTHON_CLIENT.md](PYTHON_CLIENT.md) for validated HTTP predictions and a bounded
closed-loop probe with explicit SLA goodput and error accounting.

## Minimal local container

[DEPLOYMENT.md](DEPLOYMENT.md) documents the multi-stage C++ runtime, required real
Docker golden-parity gate and Cloud Run readiness blockers. No cloud deployment
or production capacity is claimed.

## Synthetic training/export/quantization notebook

[notebooks/synthetic_export_quantization.ipynb](notebooks/synthetic_export_quantization.ipynb)
runs CPU PyTorch training, explicit ONNX export, calibration-only static INT8 QDQ,
held-out execution parity and Matplotlib plots. Install requirements plus CPU
PyTorch, then Run All in Jupyter/Colab, or execute the committed cells headlessly:

```sh
python -B scripts/notebook_smoke.py --output /tmp/notebook-parity.json
```

CI requires the same code cells and frozen parity bounds. Hosted Colab execution
has not been claimed; use a CPU kernel with the stated dependencies. Generated
labels are a toy rule, not real task accuracy; calibration and evaluation splits
are distinct. Raw ONNX files live temporarily and are cleaned up. The QDQ artifact
is for ONNX Runtime, not the C++17 HTTP or C++20 weight-only INT8 serving paths.

## Batch/thread/precision Pareto sweep

[PARETO_BENCHMARK.md](PARETO_BENCHMARK.md) defines the 18-configuration C++20
kernel sweep, raw repetitions, latency boundaries and descriptive frontier.
It does not establish HTTP batching-policy or production-capacity results.
