# Fixed-batch kernel Pareto sweep

```sh
python -B scripts/build_and_test.py
python -B scripts/pareto_benchmark.py --output /tmp/pareto-new.json
```

The wrapper compiles the C++20 probe with O3/-Werror and measures a declared grid:
batches 1/8/32 × independent caller threads 1/2/4 × FP32/INT8 weight-only.
Default: three rotated/reversed-order repetitions, 300 calls per thread/config
and 20 warmups per thread. Raw results and median summaries remain in the report.
CI requires the entire grid at 100 calls/thread and two repeats; those smoke
results are distinct from the saved local 300-call/three-repeat measurement.

Threads share an immutable deterministic untrained 16-64-32-4 GELU/layernorm/
softmax model (seed 20261224), with separate forward allocations. They are callers,
not intra-operator parallelism or serving worker/batching policies. INT8 uses
per-channel quantized weights with FP32 activations/accumulation. Both precision
caches coexist; resident-memory reduction and integer-only execution are not
claimed. Each configuration checks finite normalized probabilities and INT8
approximation max <0.02 versus FP32. Every measured call checks output identity
against the same-precision reference; no real task accuracy claim.

A readiness barrier excludes thread creation and all warmups from wall timing.
The start barrier and joins are included. Call latency times forward allocation
and math; validation and output destruction are outside call timing but inside
wall time. Throughput is all completed batch items / wall seconds. Inputs and
models are constructed before timing. No network, queue formation, admission,
HTTP or cold-start timing is included. A batch-call p99 is not per-item latency
and should not be divided by batch size to claim an individual request SLA.

Nearest-rank percentiles pool the measured calls across caller threads. The
summary uses median p99 and median items/sec across repetitions; these summaries
need not come from the same repetition. A point is dominated only when another
has at least as much throughput and at most as much p99, with one strict gain.
Ties remain. The frontier is descriptive for this finite sample, not confidence
intervals, statistical significance, recommended production tuning or a universal
FP32/INT8 speedup. Host scheduling, allocation and clock effects can heavily
influence tails; inspect raw repetitions rather than treating tiny differences
as stable wins. Historical reports describe separate fixtures and remain intact.

This completes the named Day 19 local kernel grid. Day 16 HTTP batching-policy
comparison remains unfinished, and final release/independent review are separate.

Source hashes bind the engine/header/probe to each report and are checked again
after execution to reject source changes during a run. The repository build,
cross-runtime audit and notebook explicitly disable ONNX Runtime telemetry via
its supported API before runtime sessions. The numerical checks remain required.
