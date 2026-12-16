# C++17 operator profiling

Pass a caller-owned `ml_inference::OperatorProfiler*` to `forward_unfused`,
`forward_fused`, or `forward_fused_into`. Omitting it disables clock reads and
recording. The default path still tests the null recorder at each operator;
there is no claim of zero overhead relative to an older binary.

```cpp
#include "ml_inference/engine.hpp"
#include <fstream>
// engine and input are already loaded; choose arena/output sizes for the model.
ml_inference::OperatorProfiler profiler(4096);
ml_inference::ActivationArena arena;
ml_inference::Tensor output(input.rows, engine.output_dim());
engine.forward_fused_into(input, output, arena, &profiler);
std::ofstream("trace.json") << profiler.chrome_trace();
```

Open the exported file in a Chrome Trace compatible viewer. No external service
is required. Export happens after inference and allocates; do not export on the
serving hot path. The recorder stores only operator type, layer index, elapsed
start/duration and completion status, with no inputs, weights or user identifiers.

Events use `steady_clock` and integer nanosecond representations, which do not
imply nanosecond physical accuracy or resolution. Chrome complete events (`X`)
use microsecond `ts`/`dur` values with fractional nanoseconds. `displayTimeUnit`
is only a viewer hint. Time zero is construction/reset; separately constructed
recorders have different epochs, so their timelines cannot be aligned merely by
changing the lane ID. Durations include timer/instrumentation effects.

Unfused execution emits MatMul, Bias, optional LayerNorm and Relu/Gelu, then
Softmax. Fused execution emits one FusedLinear event per entire layer (matrix
multiply, bias, normalization and activation), then Softmax. It does not invent
separate timings for operations inside a fused block. Terminal Softmax uses
layer index `num_layers()`. Allocation, copies, shape validation, queueing and
HTTP time are outside these events; their sum is not total request latency.
A scope unwinding through an exception records `completed: false`; validation
failure before an operator creates no event. Missing later events are not a
success receipt for an entire request.

The fixed event buffer is allocated at construction. Recording does not grow it;
full/zero-capacity buffers count dropped events while inference continues.
`data()[0..size())` exposes a read-only view; reset invalidates its logical
contents and clears the drop count. Reset only when no scopes are active. One
recorder belongs to one execution thread: concurrent callers must use distinct
recorders. Automatic worker-pool/HTTP propagation, cross-thread trace merging,
attention PR integration and C++20 MLIS profiling remain outside this milestone.

## Reproduce the fixture

```sh
python3 -B scripts/build_and_test.py
python3 -B scripts/profile_benchmark.py --output reports/operator_profiler.json --trace /tmp/trace.json
```

The build checks O3 and ASan/UBSan profiler tests and parses real exported JSON
in Python, comparing its microsecond fields against captured integer ns values.
The benchmark uses a deterministic untrained 16-32-4 GELU/LayerNorm/ReLU/Softmax
model, batches 1 and 32, 50 disabled warmups and 2,000 calls per mode/batch in
alternating order. Both modes reuse outputs/arenas; each enabled call records
three events and is checked for output identity. Reset, export and parity checks
are outside timings. The report records p50/p95 request time and average event
durations; no statistical significance or production capacity claim. Hardware,
compiler, thermal load and timing overhead affect results. Historical benchmark
reports describe separate models/runs and must not be overwritten as evidence
for this fixture.
