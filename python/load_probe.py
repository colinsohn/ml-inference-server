"""Finite closed-loop load probe; one outstanding request per client thread."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import math
import time

from python.client import InferenceError


def run_load(client, features, requests=100, concurrency=4, sla_ms=200, batch_rows=1):
    if (type(batch_rows) is not int or not 1 <= batch_rows <= 16
            or type(requests) is not int or not 1 <= requests <= 100000
            or type(concurrency) is not int or not 1 <= concurrency <= min(requests, 128)
            or not math.isfinite(sla_ms) or not 1 <= sla_ms <= 60000):
        raise ValueError('invalid bounded load configuration')
    values = tuple(features)
    def worker(index):
        results = []
        for _ in range(index, requests, concurrency):
            start = time.perf_counter()
            try:
                if batch_rows == 1:
                    client.predict(values, timeout_ms=math.ceil(sla_ms))
                else:
                    client.predict_batch([values] * batch_rows, timeout_ms=math.ceil(sla_ms))
                outcome = 'success'
            except InferenceError as error:
                outcome = str(error.status) if error.status else error.category
            results.append((outcome, (time.perf_counter() - start) * 1000))
        return results
    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        results = [x for group in pool.map(worker, range(concurrency)) for x in group]
    elapsed = time.perf_counter() - start
    counts = Counter(outcome for outcome, _ in results)
    latencies = sorted(latency for _, latency in results)
    good = sum(outcome == 'success' and latency <= sla_ms for outcome, latency in results)
    return {'batch_rows':batch_rows, 'items':requests*batch_rows,
            'sla_compliant_items':good*batch_rows, 'goodput_items_per_second':good*batch_rows/elapsed,
            'requests': requests, 'concurrency': concurrency, 'sla_ms': sla_ms,
            'outcomes': dict(counts), 'sla_compliant_successes': good, 'wall_seconds': elapsed,
            'goodput_requests_per_second': good / elapsed,
            'all_attempt_latency_ms': {name: latencies[math.ceil(q * len(latencies)) - 1]
                                       for name, q in [('p50', .5), ('p95', .95), ('p99', .99)]},
            'scope': 'Closed-loop finite run, new HTTP connection/request, no retries. Wall includes '
                     'thread startup/join; request latency includes serialization/transport/validation. '
                     'Goodput counts valid successful responses within client-observed SLA. '
                     'Explicit ready client batches only; no coordinated-omission correction, automatic coalescing or production capacity claim.'}
