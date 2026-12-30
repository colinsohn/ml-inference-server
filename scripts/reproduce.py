"""Reproduce tracked working-tree sources in a disposable workspace and emit evidence."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import shutil
import signal
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_step(name, command, cwd, output, receipt, env, timeout=900):
    """Keep prior steps and a hashed log even on launch failure or timeout."""
    log = output / (name + '.log')
    step = {'name': name, 'command': command, 'status': 'failed', 'timeout_seconds': timeout}
    receipt['steps'].append(step)
    (output / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(f'Running {name}; log: {log}', flush=True)
    started = time.monotonic()
    try:
        with log.open('xb') as stream:
            proc = subprocess.Popen(command, cwd=cwd, env=env, stdout=stream,
                                    stderr=subprocess.STDOUT, start_new_session=True)
            try:
                step['returncode'] = proc.wait(timeout=timeout)
            except BaseException:
                # Kill the entire disposable process group, including spawned demo servers.
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()
                raise
        if step['returncode'] != 0:
            raise RuntimeError(f'{name} exited {step["returncode"]}; see {log}')
        step['status'] = 'passed'
    finally:
        step['elapsed_seconds'] = round(time.monotonic() - started, 3)
        if log.exists():
            step['log'] = log.name
            step['log_sha256'] = digest(log)
        (output / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')


def snapshot(root, destination):
    """Copy only Git-tracked regular files; never pick up environments or raw outputs."""
    revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip()
    paths = subprocess.check_output(['git', 'ls-files', '-z'], cwd=root).decode().split('\0')
    hashes = {}
    for name in sorted(filter(None, paths)):
        relative = Path(name)
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError('unsafe tracked path')
        source = root / relative
        if source.is_symlink() or not source.is_file():
            raise ValueError(f'tracked path is not a regular file: {name}')
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        hashes[name] = digest(target)
    raw = json.dumps(hashes, sort_keys=True, separators=(',', ':')).encode()
    return {'git_revision': revision, 'tracked_working_tree_sha256': hashlib.sha256(raw).hexdigest(),
            'files_sha256': hashes,
            'dirty': bool(subprocess.check_output(['git', 'status', '--porcelain', '--untracked-files=no'], cwd=root))}


def validate_artifact(name, data):
    """Readable JSON alone is not evidence that the container met its contract."""
    if not isinstance(data, dict):
        raise ValueError(f'{name} artifact must be an object')
    if name != 'container':
        return
    error = data.get('golden_max_absolute_error')
    if (data.get('status') != 'passed' or data.get('runtime_uid') != '10001'
            or data.get('read_only') is not True
            or data.get('compiler_make_python_absent') is not True
            or type(data.get('shutdown_exit_code')) is not int or data['shutdown_exit_code'] != 0
            or type(data.get('image_bytes')) is not int or data['image_bytes'] <= 0
            or type(error) not in (int, float) or not math.isfinite(error)
            or not 0 <= error < 1e-6):
        raise ValueError('container artifact failed runtime/parity/shutdown contract')


def reproduce(output, *, root=ROOT, current_env=False, skip_container=False):
    output = Path(output)
    if not output.is_absolute():
        raise ValueError('output must be an absolute new directory')
    output.mkdir()  # Exclusive: never replace an existing receipt or user file.
    receipt = {'schema_version': 1, 'status': 'failed', 'complete': False,
               'release_authorized': False, 'independent_review_required': True,
               'python': platform.python_version(), 'machine': platform.machine(),
               'environment_mode': 'current' if current_env else 'disposable-venv',
               'steps': [], 'artifacts': {}, 'omitted_gates': ['container'] if skip_container else []}
    env = dict(os.environ, ORT_DISABLE_TELEMETRY='1', PYTHONDONTWRITEBYTECODE='1', MPLBACKEND='Agg')
    env.pop('PYTHONPATH', None)
    env.pop('PYTHONHOME', None)
    # Do not misrepresent a host-specific sanitizer override as default leak coverage.
    receipt['asan_options'] = env.get('ASAN_OPTIONS', '')
    try:
        with tempfile.TemporaryDirectory(prefix='inference-reproduce-') as temporary:
            workspace = Path(temporary)
            source = workspace / 'source'
            source.mkdir()
            receipt['source'] = snapshot(root, source)
            (output / 'source-manifest.json').write_text(json.dumps(receipt['source'], indent=2) + '\n')
            receipt['artifacts']['source-manifest.json'] = digest(output / 'source-manifest.json')
            python = sys.executable
            if not current_env:
                run_step('create-venv', [python, '-m', 'venv', str(workspace / 'venv')], source, output, receipt, env)
                python = str(workspace / 'venv/bin/python')
                run_step('install-torch-cpu', [python, '-m', 'pip', 'install', '--index-url',
                         'https://download.pytorch.org/whl/cpu', 'torch'], source, output, receipt, env)
                run_step('install-requirements', [python, '-m', 'pip', 'install', '-r', 'requirements.txt'],
                         source, output, receipt, env)
            run_step('receipt-regressions', [python, '-B', '-m', 'unittest', 'discover', '-s', 'tests',
                     '-p', 'test_reproduce.py'], source, output, receipt, env)
            run_step('unified-build', [python, '-B', 'scripts/build_and_test.py'], source, output, receipt, env)
            gates = [('loopback-batches', 'http_load_audit.py', ['--batch-policies']),
                     ('notebook', 'notebook_smoke.py', []),
                     ('pareto', 'pareto_benchmark.py', ['--iterations', '100', '--repeats', '2'])]
            if not skip_container:
                gates.append(('container', 'container_smoke.py', []))
            for name, script, flags in gates:
                artifact = output / (name + '.json')
                run_step(name, [python, '-B', 'scripts/' + script, *flags, '--output', str(artifact)],
                         source, output, receipt, env, timeout=600)
                # A successful child must also leave a readable evidence artifact.
                validate_artifact(name, json.loads(artifact.read_text()))
                receipt['artifacts'][artifact.name] = digest(artifact)
            versions = output / 'versions.json'
            run_step('versions', [python, '-c',
                     'import json,sys,torch,onnx,onnxruntime,numpy,matplotlib; '
                     'from pathlib import Path; '
                     'Path(sys.argv[1]).write_text(json.dumps({m.__name__:m.__version__ for m in '
                     '(torch,onnx,onnxruntime,numpy,matplotlib)}))', str(versions)], source, output, receipt, env)
            receipt['dependency_versions'] = json.loads(versions.read_text())
            receipt['artifacts'][versions.name] = digest(versions)
            receipt['complete'] = not skip_container
            receipt['status'] = 'passed' if receipt['complete'] else 'partial'
    except Exception as error:
        receipt['status'] = 'failed'
        receipt['complete'] = False
        receipt['error'] = {'type': type(error).__name__, 'message': str(error)}
    finally:
        (output / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt, indent=2), flush=True)
    print(f'{receipt["status"]}: {output / "receipt.json"}', flush=True)
    return 1 if receipt['status'] == 'failed' else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True, help='absolute directory that does not exist')
    parser.add_argument('--use-current-env', action='store_true', help='CI: use installed dependencies instead of a new venv')
    parser.add_argument('--skip-container', action='store_true', help='local-only partial receipt; cannot pass complete verification')
    args = parser.parse_args()
    return reproduce(args.output, current_env=args.use_current_env, skip_container=args.skip_container)


if __name__ == '__main__':
    sys.exit(main())
