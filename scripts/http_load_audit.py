"""Measure one fixed C++17 loopback server configuration at three client concurrencies."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import select
import struct
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from python.client import InferenceClient
from python.load_probe import run_load


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--batch-policies', action='store_true')
    args = parser.parse_args()
    model = ROOT / 'artifacts/fraud_scorer_v1.bin'
    data = (ROOT / 'artifacts/golden_inputs.bin').read_bytes()
    rows, cols = struct.unpack('<II', data[:8])
    if rows < 1 or len(data) != 8 + rows * cols * 4:
        raise ValueError('malformed generated fixture')
    features = struct.unpack(f'<{cols}f', data[8:8+cols*4])
    golden = json.loads((ROOT / 'artifacts/golden_test_vectors.json').read_text())
    proc = subprocess.Popen([str(ROOT / 'build/ml-infer-cli'), 'serve', str(model),
                             'fraud_scorer', '0', '4', '64'], stdout=subprocess.PIPE, text=True)
    try:
        if not select.select([proc.stdout], [], [], 10)[0]:
            raise RuntimeError('server startup timeout')
        banner = proc.stdout.readline().strip()
        if not banner.startswith('LISTENING 127.0.0.1:'):
            raise RuntimeError('server did not start')
        client = InferenceClient('http://127.0.0.1:' + banner.split(':')[-1],
                                 'fraud_scorer', len(golden['expected_outputs'][0]))
        output = client.predict(features)
        error = max(abs(a-b) for a,b in zip(output, golden['expected_outputs'][0]))
        if error >= 1e-6:
            raise RuntimeError('golden parity failed')
        policies = (1,4,16) if args.batch_policies else (1,)
        runs = []
        for batch_rows in policies:
            batch_output = client.predict_batch([features] * batch_rows)
            batch_error = max(abs(a-b) for row in batch_output for a,b in zip(row, golden['expected_outputs'][0]))
            if batch_error >= 1e-6:
                raise RuntimeError('batch golden parity failed')
            for _ in range(10):
                client.predict_batch([features] * batch_rows)
            for concurrency in (1,4,16):
                measured = run_load(client, features, requests=100, concurrency=concurrency,
                                    sla_ms=200, batch_rows=batch_rows)
                measured['batch_golden_max_absolute_error'] = batch_error
                runs.append(measured)
        report = {'schema_version':1, 'workers':4, 'queue_capacity':64, 'warmups_per_policy':10,
                  'fixture':'repeated first golden row, synthetic model',
                  'model_sha256':hashlib.sha256(model.read_bytes()).hexdigest(),
                  'golden_max_absolute_error':error, 'python':platform.python_version(),
                  'machine':platform.machine(),
                  'client_batch_policies':list(policies), 'runs':runs,
                  'limitations':'One finite fixed-order run/config, fixed admission settings and ready client batches; '
                                'no automatic coalescing, realistic arrivals, statistical significance or production capacity claim.'}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2)+'\n')
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill(); proc.wait(timeout=5)
        proc.stdout.close()


if __name__ == '__main__':
    main()
