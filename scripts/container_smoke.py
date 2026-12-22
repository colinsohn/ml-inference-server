"""Real Linux Docker build/runtime gate; loopback host network only, no publication."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from python.client import InferenceClient


def command(*args, **kwargs):
    return subprocess.check_output(['docker', *args], text=True, timeout=180, **kwargs).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    tag = 'portfolio-infer-test:' + uuid.uuid4().hex
    container = None
    try:
        subprocess.run(['docker', 'build', '-t', tag, str(ROOT)], check=True, timeout=300)
        metadata = json.loads(command('image', 'inspect', tag))[0]
        if metadata['Config']['User'] != '10001:10001':
            raise RuntimeError('runtime must use unprivileged uid')
        container = command('run', '-d', '--read-only', '--cap-drop', 'ALL',
                            '--security-opt', 'no-new-privileges', '--network', 'host',
                            '--mount', f'type=bind,src={ROOT / "artifacts/fraud_scorer_v1.bin"},dst=/models/model.bin,readonly',
                            tag, 'serve', '/models/model.bin', 'fraud_scorer', '0', '2', '16')
        port = None
        for _ in range(100):
            logs = command('logs', container)
            for line in logs.splitlines():
                if line.startswith('LISTENING 127.0.0.1:'):
                    port = int(line.split(':')[-1])
            if port is not None:
                break
            if command('inspect', '-f', '{{.State.Running}}', container) != 'true':
                raise RuntimeError('container exited before readiness')
            time.sleep(.1)
        if port is None:
            raise RuntimeError('container readiness timeout')
        import struct
        data = (ROOT / 'artifacts/golden_inputs.bin').read_bytes()
        _, cols = struct.unpack('<II', data[:8])
        features = struct.unpack(f'<{cols}f', data[8:8+4*cols])
        golden = json.loads((ROOT / 'artifacts/golden_test_vectors.json').read_text())['expected_outputs'][0]
        result = InferenceClient(f'http://127.0.0.1:{port}', 'fraud_scorer', len(golden)).predict(features)
        error = max(abs(a-b) for a,b in zip(result, golden))
        if error >= 1e-6:
            raise RuntimeError('container golden parity failed')
        command('exec', container, 'sh', '-c',
                'test ! -e /usr/bin/g++ && test ! -e /usr/bin/make && test ! -e /usr/bin/python3')
        uid = command('exec', container, 'id', '-u')
        if uid != '10001':
            raise RuntimeError('unexpected runtime uid')
        command('stop', '--time', '5', container)
        exit_code = int(command('inspect', '-f', '{{.State.ExitCode}}', container))
        if exit_code != 0:
            raise RuntimeError('container did not stop cleanly')
        receipt = {'status':'passed', 'runtime_uid':uid, 'read_only':True,
                   'image_bytes':metadata['Size'], 'golden_max_absolute_error':error,
                   'compiler_make_python_absent':True, 'shutdown_exit_code':exit_code,
                   'scope':'Linux host-network loopback fixture only; no external bind, cloud deployment or capacity claim.'}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(receipt, indent=2)+'\n')
        print(json.dumps(receipt))
    finally:
        if container:
            subprocess.run(['docker', 'rm', '-f', container], check=False, timeout=30)
        subprocess.run(['docker', 'image', 'rm', tag], check=False, timeout=30)


if __name__ == '__main__':
    main()
