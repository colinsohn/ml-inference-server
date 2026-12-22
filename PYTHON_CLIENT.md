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

This is the client/load foundation for Day 16. Comparing batching policies is
still outstanding: current HTTP serving handles individual feature vectors and
this fixture does not enable dynamic batching. Do not mark the full milestone
complete from these fixed-policy measurements. Existing attention/C++20 and
historical benchmark reports describe different paths and provenance.
