# Loopback Python client and closed-loop probe

After `python -B scripts/build_and_test.py`, use the dependency-free client:

```python
from python.client import InferenceClient
from python.load_probe import run_load
client = InferenceClient('http://127.0.0.1:8080', 'fraud_scorer', output_dim=4)
probabilities = client.predict([0.0] * 16, timeout_ms=200)  # match model dimensions
report = run_load(client, [0.0] * 16, requests=100, concurrency=4, sla_ms=200)
```

Start the C++ server separately with the model's actual feature/output dimensions.
Run `python -B scripts/http_load_audit.py --output /tmp/http-load.json` for a fully
managed ephemeral-server fixture using the generated golden model and first row.
It checks golden parity, warms ten requests, and measures 100 requests each at
client concurrency 1, 4 and 16, fixed four server workers and queue cap 64.

Each caller has one outstanding request. Work is split across a bounded number
of threads without an unbounded submitted-future queue. Every attempt contributes
to latency percentiles; errors count by HTTP code/transport/invalid response.
Goodput counts valid successful responses whose observed latency meets the SLA,
divided by full wall time including thread startup/join. A slow valid response
counts as successful but not SLA compliant. This is closed-loop finite traffic,
with coordinated omission and warm-cache effects; it is not an open-loop load
model, sustained production capacity, or a statistically significant comparison.

Requests use independent connections, no retries or environmental proxies, and
never follow redirects. This SDK intentionally accepts loopback HTTP only and
has no production authentication/TLS capability. Transport timeout is a socket
operation bound, not a guaranteed total wall deadline. Server timeout_ms is a
separate admission/deadline budget. Inputs must be finite numbers and fit the
64 KiB body cap. Responses must match model/output shape and contain finite,
nonnegative normalized probabilities; malformed/oversized output fails closed.
`InferenceError` distinguishes HTTP status, transport and invalid responses.

The original single-row audit remains historical baseline evidence. The bounded
explicit-client policy comparison below extends that foundation; it does not
enable dynamic coalescing of independently arriving HTTP requests. Existing attention/C++20 and
historical benchmark reports describe different paths and provenance.

## Explicit bounded request batches

`predict_batch(rows, timeout_ms=200)` accepts 1..16 equally sized nonempty feature
rows and returns one probability vector per row. The batch route is
`POST /v1/models/{model}:predict-batch/{rows}` with row-major flattened `features`;
the original single-row route remains compatible. Responses contain flat
row-major probabilities, `batch_rows`, `output_dim`; legacy `predicted_class`
refers to the first row. The SDK validates every row's probability sum.

Each batch is one task in the existing bounded serving queue with its model
snapshot and queue-deadline/admission checks. No direct inference bypass is added.
Queue capacity and Prometheus completed counts are **requests**, not rows; each
HTTP request retains the 64 KiB body limit and batch cap16. Per-worker activation
arena capacity remains fixed; oversized model/batch requirements fail rather than
growing it. Deadline/admission estimates are heuristic and do not promise a hard
end-to-end execution bound. HTTP timeout_ms now rejects nonfinite/out-of-range
values before integer conversion (0..60000 ms; zero retains deadline rejection).

```python
probabilities = client.predict_batch([[0.0]*16 for _ in range(4)])
report = run_load(client, [0.0]*16, requests=100, concurrency=4,
                  sla_ms=200, batch_rows=4)
```

`goodput_items_per_second` counts compliant whole-batch rows; request goodput is
still reported separately. Batch latency is measured from ready-batch submission
to response validation, excluding time to collect rows. This is explicit caller
batching, not automatic coalescing of independent requests.

Run `python -B scripts/http_load_audit.py --batch-policies --output /tmp/batch-policies.json`
for the declared request policies 1/4/16 rows × concurrency1/4/16, fixed server
workers4/queue64. Each policy gets ten warmups and every policy is checked against
golden output before measurement; then 100 requests/config in fixed order. The
saved report retains all nine configurations. One warm-cache finite run has
coordinated omission/order effects, not sustained production capacity or a
statistically significant scaling result. Day16 covers this explicit-client
policy comparison; dynamic cross-request batching remains outside HTTP serving.

Numeric validation rejects integers too large for finite transport/runtime numeric
handling before opening a request. Oversized numeric response values are classified
as `invalid_response`. Explicit `output_dim` metadata must be an integer, excluding
booleans and floats; omitted legacy single-row metadata remains compatible.
