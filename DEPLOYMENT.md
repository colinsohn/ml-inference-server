# Local container and cloud readiness review

Reviewed December 21, 2026 (Pacific). No cloud resources were created and no
billable API was called. This image is a local C++17 runtime; it is not a
Cloud Run service deployment.

## Build and verify locally

```sh
python -B scripts/build_and_test.py
python -B scripts/container_smoke.py --output /tmp/container-smoke.json
```

The first command generates the synthetic golden model outside Git. The second
requires Linux Docker, builds both stages and starts only its own disposable
container. It mounts the model read-only, drops capabilities, uses uid10001 and
a read-only root filesystem, verifies golden prediction error below 1e-6 and
clean SIGTERM shutdown, then removes only its own container/tag. The receipt
records actual image bytes, uid, parity and shutdown exit code. CI requires this
gate and retains its receipt as an artifact. Local Docker unavailability does
not imply the image passed; inspect the actual CI gate.

The builder compiles the existing C++17 CLI with Make; it does not run Python
export/parity suites without their dependencies. The runtime has no compiler,
Make, Python, model weights or source checkout. Models are caller-mounted files;
image build context is restricted to Makefile/include/src plus Dockerfile.
The base tag is mutable and apt packages can change: this is a reproducible
procedure, not a claim of byte-identical images or a vulnerability audit.

For a manual local run after generating the model:

```sh
docker build -t portfolio-inference:local .
docker run --rm --read-only --cap-drop ALL --security-opt no-new-privileges \
  --network host \
  --mount type=bind,src="$PWD/artifacts/fraud_scorer_v1.bin",dst=/models/model.bin,readonly \
  portfolio-inference:local serve /models/model.bin fraud_scorer 8080 4 64
```

Host networking here is a Linux test arrangement. The application remains bound
to 127.0.0.1, with no published external listener; ordinary `-p` forwarding does
not make that container-loopback listener reachable. This is not a production
networking/authentication design. No registry push is needed for local testing.

## Cloud Run scale-to-zero guide: blocked prerequisites

The current loopback-only listener does not meet the Cloud Run ingress contract.
A future separately reviewed deployment change must add explicit external bind
configuration and PORT handling, plus authentication, model delivery, shutdown
and startup/health checks. Do not deploy this image as an ingress service as-is.
The existing loopback SDK is also a local test client, not a production client.

After those prerequisites are implemented and verified, an authorized deployment
would need an image registry, region, CPU/memory allocation, request concurrency,
timeout and max-instance budget chosen from measured workload requirements.
Review a zero minimum-instance setting for scale-to-zero and the tradeoff of
cold-start/model-load latency. This document does not provision those resources
or assert a latency bound. Keep any eventual deployment separate from CI.

Cost review: scale-to-zero is not a zero-invoice guarantee. Compute/memory usage,
billing mode, region and account-wide allowances must be considered, as must
image build/registry and network costs where applicable. No numerical monthly
estimate is justified by the short synthetic loopback benchmark; no free-tier
eligibility or exact bill is claimed. Recheck current rates before any future
paid deployment, which requires separate authorization.

Primary sources checked on the review date:

- [Runtime contract](https://docs.cloud.google.com/run/docs/container-contract): ingress must bind 0.0.0.0 and respect its port configuration; loopback is insufficient.
- [Minimum instances](https://docs.cloud.google.com/run/docs/configuring/min-instances): warm minimum instances incur cost and affect scaling/cold starts.
- [Pricing](https://cloud.google.com/run/pricing): region/billing mode and resource usage determine charges, with account-level allowances.

Day 17 container/guide work is distinct from actual cloud readiness, and the
portfolio final release audit/independent review remain separate gates.
