# Reproduce and explore the inference server

From a fresh public clone on Linux with Python 3.12 (tested), Git, a C++20 compiler,
Python venv support and a working Docker daemon:

```sh
git clone https://github.com/colinsohn/ml-inference-server.git
cd ml-inference-server
python3 -B scripts/reproduce.py --output /tmp/inference-walkthrough-001
```

Choose a **new absolute directory** each time. The command downloads CPU PyTorch
and requirements into a temporary venv, copies only tracked working-tree files to
a temporary source directory, then runs receipt regressions, the full unified
normal/ASan/UBSan build, real loopback batch demo/load comparison, notebook,
18-configuration Pareto smoke and actual Docker golden-parity/shutdown smoke.
Generated models/builds/reports stay in that disposable copy; your checkout and
historical measured reports are untouched. Temporary sources, models and venv
are removed on success or failure. Untracked files are excluded; stage any new
source before testing it. The tracked working-tree bytes, including tracked edits,
are hashed in source-manifest.json; a dirty tree is explicitly labelled.

Watch the printed per-step log paths while the command runs. Open receipt.json
for exit status, timings, log/artifact hashes, dependency versions, source revision
and source manifest. A failed command stops later gates, exits nonzero and retains
the receipt plus completed logs. Timeouts kill the disposable process group,
including child servers. Existing output is never overwritten. Dependency
installation needs network; runtime demo traffic is loopback. ONNX Runtime's
supported telemetry opt-out is set before dependency/runtime imports.
Dependencies include version ranges, so the receipt records actual versions;
this is reproducible verification, not a byte-identical build promise.

Without Docker, add `--skip-container` for local exploration. This exits zero
when the remaining checks pass but records **partial**, `complete: false` and
`omitted_gates: ["container"]`; it cannot establish complete acceptance. On a
traced host where LeakSanitizer cannot run, `ASAN_OPTIONS=detect_leaks=0` is a
local limitation recorded verbatim, not leak-coverage evidence. CI uses the same
orchestrator with `--use-current-env` after dependency installation and preserves
receipts/logs even when a step fails. It requires Docker and does not skip gates.

## Read the demonstration

1. In loopback-batches.json, inspect golden parity, each batch/concurrency pair,
   request goodput versus item goodput and whole-batch SLA completion. The server
   actually receives client-supplied batches 1/4/16 at concurrency 1/4/16; it is
   stopped before the next gate. These are finite synthetic measurements, not
   automatic coalescing, arrival-process modelling or production capacity.
2. Compare notebook.json (trained ORT QDQ model) with pareto.json (separate C++20
   weight-only fixture). Different models, precision paths and timing boundaries
   prohibit combining the numbers into a serving speedup.
3. Inspect container.json for the real nonroot/read-only runtime and mounted
   golden model. This local Linux container check does not deploy Cloud Run.

For an interactive request session in a disposable development clone with the
same dependencies installed, run `python -B scripts/build_and_test.py`, then:

```sh
build/ml-infer-cli serve artifacts/fraud_scorer_v1.bin fraud_scorer 0 4 64
# Copy the printed 127.0.0.1 port into another terminal:
curl http://127.0.0.1:PORT/healthz
curl http://127.0.0.1:PORT/metrics
```

Use the SDK examples in [PYTHON_CLIENT.md](PYTHON_CLIENT.md) for valid synthetic
feature vectors and batch predictions. Stop the server with Ctrl-C. The complete
one-command walkthrough performs this SDK interaction automatically using the
exported golden fixture. No public endpoint, real customer/model data or hosted
notebook is required.

Passing this walkthrough is technical evidence. Every receipt keeps
`release_authorized: false` and `independent_review_required: true`. Day 21 final
acceptance and the two-project capacity decision require separate review.

Container evidence is validated after the subprocess exits: a readable JSON file
alone is insufficient. The receipt must report passed status, uid10001, read-only
runtime, absent compiler/Make/Python, integer zero shutdown status, positive integer
image size and finite nonnegative golden error below1e-6. Incomplete, contradictory
or non-object evidence fails the walkthrough before version collection. These are
consistency checks of the existing real Docker gate, not signed attestation or
independent release approval.
