"""Failure evidence, source isolation and no-overwrite regressions for reproduction."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

SPEC = importlib.util.spec_from_file_location('reproduce', Path(__file__).resolve().parents[1] / 'scripts/reproduce.py')
r = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(r)


CONTAINER = {'status':'passed', 'runtime_uid':'10001', 'read_only':True,
             'compiler_make_python_absent':True, 'shutdown_exit_code':0,
             'image_bytes':1234, 'golden_max_absolute_error':1e-8}


class ReproductionTests(unittest.TestCase):
    def test_nonzero_preserves_prior_steps_and_log(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            receipt = {'steps': []}
            r.run_step('ok', [sys.executable, '-c', 'print("prior")'], tmp, output, receipt, os.environ)
            with self.assertRaises(RuntimeError):
                r.run_step('bad', [sys.executable, '-c', 'print("failure");exit(7)'], tmp, output, receipt, os.environ)
            self.assertEqual([s['status'] for s in receipt['steps']], ['passed', 'failed'])
            self.assertEqual(receipt['steps'][1]['returncode'], 7)
            self.assertIn('failure', (output / 'bad.log').read_text())
            self.assertEqual(receipt['steps'][1]['log_sha256'], r.digest(output / 'bad.log'))

    def test_timeout_and_launch_error_are_recorded(self):
        with tempfile.TemporaryDirectory() as tmp:
            receipt = {'steps': []}
            with self.assertRaises(subprocess.TimeoutExpired):
                r.run_step('timeout', [sys.executable, '-c', 'import time;time.sleep(10)'], tmp,
                           Path(tmp), receipt, os.environ, timeout=0.05)
            with self.assertRaises(FileNotFoundError):
                r.run_step('missing', ['/nonexistent/inference-command'], tmp, Path(tmp), receipt, os.environ)
            self.assertTrue(all(s['status'] == 'failed' and 'log_sha256' in s for s in receipt['steps']))

    def test_snapshot_excludes_untracked_and_binds_dirty_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'repo'
            root.mkdir()
            subprocess.run(['git', 'init', '-q', str(root)], check=True)
            (root / 'source').write_text('original')
            subprocess.run(['git', 'add', 'source'], cwd=root, check=True)
            subprocess.run(['git', '-c', 'user.name=Test', '-c', 'user.email=test@example.invalid',
                            'commit', '-qm', 'fixture'], cwd=root, check=True)
            (root / 'source').write_text('working edit')
            (root / 'private-untracked').write_text('excluded')
            copied = Path(tmp) / 'copy'
            copied.mkdir()
            manifest = r.snapshot(root, copied)
            self.assertEqual(list(manifest['files_sha256']), ['source'])
            self.assertTrue(manifest['dirty'])
            (copied / 'source').write_text('generated')
            self.assertEqual((root / 'source').read_text(), 'working edit')
            self.assertFalse((copied / 'private-untracked').exists())

    def test_failed_setup_writes_receipt_and_never_overwrites(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'receipt'
            with patch.object(r, 'snapshot', side_effect=RuntimeError('missing git')):
                self.assertEqual(r.reproduce(output), 1)
            receipt = json.loads((output / 'receipt.json').read_text())
            self.assertEqual(receipt['status'], 'failed')
            self.assertFalse(receipt['complete'])
            self.assertFalse(receipt['release_authorized'])
            before = (output / 'receipt.json').read_bytes()
            with self.assertRaises(FileExistsError):
                r.reproduce(output)
            self.assertEqual(before, (output / 'receipt.json').read_bytes())

    def test_partial_receipt_cannot_claim_complete_or_release(self):
        # Synthetic orchestration only: actual runtime gates run separately in CI.
        def fake_step(name, command, cwd, output, receipt, env, timeout=900):
            receipt['steps'].append({'name': name, 'status': 'passed'})
            if '--output' in command:
                Path(command[command.index('--output') + 1]).write_text(json.dumps(CONTAINER if name == 'container' else {}))
            if name == 'versions':
                (output / 'versions.log').write_text('diagnostic warning\n')
                (output / 'versions.json').write_text('{}')
        with tempfile.TemporaryDirectory() as tmp:
            for skip in (True, False):
                output = Path(tmp) / str(skip)
                with patch.object(r, 'snapshot', return_value={}), patch.object(r, 'run_step', side_effect=fake_step):
                    self.assertEqual(r.reproduce(output, current_env=True, skip_container=skip), 0)
                receipt = json.loads((output / 'receipt.json').read_text())
                self.assertEqual(receipt['complete'], not skip)
                self.assertEqual(receipt['status'], 'partial' if skip else 'passed')
                self.assertFalse(receipt['release_authorized'])
                self.assertTrue(receipt['independent_review_required'])
                self.assertEqual('container' in [s['name'] for s in receipt['steps']], not skip)

    def test_missing_child_artifact_stops_later_gates(self):
        def fake_step(name, command, cwd, output, receipt, env, timeout=900):
            receipt['steps'].append({'name': name, 'status': 'passed'})
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'receipt'
            with patch.object(r, 'snapshot', return_value={}), patch.object(r, 'run_step', side_effect=fake_step):
                self.assertEqual(r.reproduce(output, current_env=True), 1)
            receipt = json.loads((output / 'receipt.json').read_text())
            self.assertFalse(receipt['complete'])
            self.assertEqual(receipt['status'], 'failed')
            self.assertEqual(receipt['steps'][-1]['name'], 'loopback-batches')
            self.assertEqual(receipt['error']['type'], 'FileNotFoundError')

    def test_cleanup_failure_cannot_leave_a_passed_receipt(self):
        def fake_step(name, command, cwd, output, receipt, env, timeout=900):
            receipt['steps'].append({'name': name, 'status': 'passed'})
            if '--output' in command:
                Path(command[command.index('--output') + 1]).write_text(json.dumps(CONTAINER if name == 'container' else {}))
            if name == 'versions':
                (output / 'versions.log').write_text('diagnostic warning\n')
                (output / 'versions.json').write_text('{}')
        with tempfile.TemporaryDirectory() as tmp:
            class CleanupFailure:
                def __enter__(self):
                    return tmp
                def __exit__(self, *args):
                    raise OSError('synthetic cleanup failure')
            output = Path(tmp) / 'receipt'
            with patch.object(r.tempfile, 'TemporaryDirectory', return_value=CleanupFailure()), \
                 patch.object(r, 'snapshot', return_value={}), \
                 patch.object(r, 'run_step', side_effect=fake_step):
                self.assertEqual(r.reproduce(output, current_env=True), 1)
            receipt = json.loads((output / 'receipt.json').read_text())
            self.assertEqual(receipt['status'], 'failed')
            self.assertFalse(receipt['complete'])
            self.assertEqual(receipt['error']['type'], 'OSError')

    def test_container_artifact_contract_rejects_incomplete_or_invalid_evidence(self):
        r.validate_artifact('container', CONTAINER)
        for value in ({}, [], None):
            with self.subTest(value=value), self.assertRaises(ValueError):
                r.validate_artifact('container', value)
        for key, value in [('status','failed'), ('runtime_uid','0'), ('read_only',1),
                           ('compiler_make_python_absent',False), ('shutdown_exit_code',False),
                           ('shutdown_exit_code',1), ('image_bytes',True), ('image_bytes',0),
                           ('golden_max_absolute_error',float('nan')),
                           ('golden_max_absolute_error',float('inf')),
                           ('golden_max_absolute_error',-1), ('golden_max_absolute_error',1e-6)]:
            bad = dict(CONTAINER, **{key:value})
            with self.subTest(key=key,value=value), self.assertRaises(ValueError):
                r.validate_artifact('container', bad)

    def test_failed_container_json_cannot_complete_or_run_versions(self):
        def fake_step(name, command, cwd, output, receipt, env, timeout=900):
            receipt['steps'].append({'name':name,'status':'passed'})
            if '--output' in command:
                Path(command[command.index('--output')+1]).write_text(
                    json.dumps({'status':'failed'} if name == 'container' else {}))
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)/'receipt'
            with patch.object(r,'snapshot',return_value={}), patch.object(r,'run_step',side_effect=fake_step):
                self.assertEqual(r.reproduce(output,current_env=True),1)
            receipt = json.loads((output/'receipt.json').read_text())
            self.assertEqual(receipt['status'],'failed')
            self.assertFalse(receipt['complete'])
            self.assertFalse(receipt['release_authorized'])
            self.assertEqual(receipt['steps'][-1]['name'],'container')
            self.assertNotIn('container.json',receipt['artifacts'])


if __name__ == '__main__':
    unittest.main()
